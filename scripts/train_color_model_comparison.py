"""固定按帧80/20开发划分，比较色彩统计、卷积及混合模型。"""
import argparse
import hashlib
import json
import random
import time
from pathlib import Path
from collections import Counter

import cv2
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from train_color_patch_model import NAMES, PatchDataset, SmallColorNet


def fixed_split(rows):
    groups = {}
    for i,r in enumerate(rows):
        groups.setdefault((r['video'],r['source_frame_id']),[]).append(i)
    keys = sorted(groups)
    best = None
    # 只根据数量平衡划分，禁止根据模型成绩挑验证集。
    for seed in range(42,442):
        rng=random.Random(seed);chosen=[]
        for video in sorted({k[0] for k in keys}):
            part=[k for k in keys if k[0]==video];rng.shuffle(part)
            chosen+=part[:round(len(part)*.2)]
        val=sorted(i for k in chosen for i in groups[k]);counts=Counter(rows[i]['label'] for i in val)
        score=sum((counts[n]-100)**2 for n in NAMES)+2*(len(val)-700)**2
        if best is None or score<best[0]:best=(score,seed,val)
    val=best[2];held=set(val);train=[i for i in range(len(rows)) if i not in held]
    assert not {(rows[i]['video'],rows[i]['source_frame_id']) for i in train}&{(rows[i]['video'],rows[i]['source_frame_id']) for i in val}
    return train,val,best[1]


def color_features(image,mask):
    """像素统计只使用输入图和目标掩码，不使用来源或姿态标签。"""
    result=[]
    valid=mask>0
    rgb=image.astype(np.float32)/255
    hsv=cv2.cvtColor(rgb,cv2.COLOR_RGB2HSV);hsv[:,:,0]/=360
    lab=cv2.cvtColor(rgb,cv2.COLOR_RGB2LAB);lab=(lab+np.array([0,128,128],np.float32))/np.array([100,255,255],np.float32)
    for region in [valid,np.any(image>0,axis=2)]:
        for space in [rgb,hsv,lab]:
            pixels=space[region]
            if not len(pixels):pixels=np.zeros((1,3),np.float32)
            result.extend(np.quantile(pixels,[.1,.25,.5,.75,.9],axis=0).ravel())
            result.extend(pixels.mean(0));result.extend(pixels.std(0))
            for channel in range(3):
                hist,_=np.histogram(pixels[:,channel],bins=12,range=(0,1))
                result.extend(hist/max(1,hist.sum()))
    h,w=mask.shape
    result.extend([valid.mean(),min(h,w)/max(h,w),np.log1p(valid.sum())/12])
    return np.asarray(result,np.float32)


class FeatureMLP(nn.Module):
    def __init__(self,n,hidden=128):
        super().__init__();self.net=nn.Sequential(nn.Linear(n,hidden),nn.LayerNorm(hidden),nn.SiLU(),nn.Dropout(.15),nn.Linear(hidden,64),nn.SiLU(),nn.Linear(64,7))
    def forward(self,x,f):return self.net(f)


class HybridNet(nn.Module):
    def __init__(self,n):
        super().__init__();self.cnn=SmallColorNet();self.statistics=nn.Sequential(nn.Linear(n,64),nn.LayerNorm(64),nn.SiLU())
        self.head=nn.Sequential(nn.Linear(128,64),nn.SiLU(),nn.Dropout(.1),nn.Linear(64,7))
    def forward(self,x,f):return self.head(torch.cat([self.cnn.pool(self.cnn.features(x)).flatten(1),self.statistics(f)],1))


class ColorCNN(nn.Module):
    def __init__(self,n):
        super().__init__();layers=[];a=4
        for b in [16,32,64]:
            layers.extend([nn.Conv2d(a,b,3,padding=1),nn.BatchNorm2d(b),nn.SiLU(),nn.MaxPool2d(2)]);a=b
        self.body=nn.Sequential(*layers);self.head=nn.Linear(64,7)
    def forward(self,x,f):
        z=self.body(x);mask=nn.functional.interpolate(x[:,3:4],size=z.shape[-2:],mode='area')
        return self.head((z*mask).sum((2,3))/mask.sum((2,3)).clamp_min(.01))


class Baseline(nn.Module):
    def __init__(self,n):super().__init__();self.net=SmallColorNet()
    def forward(self,x,f):return self.net(x)


MODELS={'baseline':Baseline,'feature_mlp':FeatureMLP,'hybrid':HybridNet,'masked_cnn':ColorCNN}


def metrics(prob,y):
    pred=prob.argmax(1);m=np.zeros((7,7),int)
    for a,b in zip(y,pred):m[a,b]+=1
    recall=m.diagonal()/np.maximum(1,m.sum(1))
    return dict(accuracy=float(np.mean(pred==y)),macro_recall=float(recall.mean()),per_class_recall=recall.tolist(),confusion=m.tolist(),known_color_accuracy=float(m[:6,:6].trace()/max(1,m[:6,:6].sum())),known_color_coverage=float(m[:6,:6].sum()/max(1,m[:6].sum())),known_color_correct_fraction=float(m[:6,:6].trace()/max(1,m[:6].sum())),red_as_orange=int(m[4,5]),orange_as_red=int(m[5,4]))


def prepare(root,out):
    manifest=json.loads((root/'dataset.json').read_text());rows=manifest['samples'];train,val,seed=fixed_split(rows)
    split=dict(train=[rows[i]['id'] for i in train],validation=[rows[i]['id'] for i in val],group='video+source_frame_id',seed=seed,train_count=len(train),validation_count=len(val),validation_class_counts=dict(Counter(rows[i]['label'] for i in val)),dataset_sha256=hashlib.sha256((root/'dataset.json').read_bytes()).hexdigest())
    out.mkdir(parents=True,exist_ok=True)
    if (out/'split.json').exists():assert json.loads((out/'split.json').read_text())==split
    (out/'split.json').write_text(json.dumps(split,indent=2))
    ds=PatchDataset(root,rows);images=torch.stack([ds[i][0] for i in range(len(ds))]);features=[]
    for r in rows:
        image=cv2.imread(str(root/r['image']))[:,:,::-1].copy();mask=cv2.imread(str(root/r['mask']),0);features.append(color_features(image,mask))
    features=torch.tensor(np.stack(features));labels=torch.tensor([NAMES.index(r['label']) for r in rows])
    return rows,train,val,images,features,labels


def train_model(name,arrays,output,epochs,seed=42,device='cpu'):
    rows,train,val,x,f,y=arrays;random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    mean=f[train].mean(0);std=f[train].std(0).clamp_min(.025);f=(f-mean)/std
    model=MODELS[name](f.shape[1]).to(device);optimizer=torch.optim.AdamW(model.parameters(),lr=.002,weight_decay=.001);scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,epochs)
    loader=DataLoader(TensorDataset(x[train],f[train],y[train]),batch_size=96,shuffle=True)
    output.mkdir(exist_ok=True,parents=True);history=[];best=(-1,-1);started=time.perf_counter()
    for epoch in range(epochs):
        model.train();loss_sum=0
        for image,feature,label in loader:
            image,feature,label=image.to(device),feature.to(device),label.to(device)
            optimizer.zero_grad(set_to_none=True);logits=model(image,feature);loss=nn.functional.cross_entropy(logits,label);loss.backward();optimizer.step();loss_sum+=loss.item()*len(label)
        scheduler.step();model.eval()
        with torch.no_grad():p=torch.cat([model(x[idx].to(device),f[idx].to(device)).softmax(1).cpu() for idx in [val[i:i+128] for i in range(0,len(val),128)]]).numpy()
        m=metrics(p,y[val].numpy());h=dict(epoch=epoch+1,loss=loss_sum/len(train),**m);history.append(h)
        # 六种真实颜色是用户指定目标；预测uncertain依然算错误。
        score=(m['known_color_correct_fraction'],m['accuracy'])
        if score>best:
            best=score;torch.save(dict(model_name=name,state_dict=model.state_dict(),feature_mean=mean,feature_std=std,feature_count=f.shape[1],classes=NAMES,parameter_count=sum(t.numel() for t in model.parameters()),selected_epoch=epoch+1),output/'best.pt')
            (output/'predictions.json').write_text(json.dumps([dict(id=rows[i]['id'],truth=int(y[i]),prediction=int(p[j].argmax()),probabilities=p[j].tolist()) for j,i in enumerate(val)],indent=2))
            (output/'report.json').write_text(json.dumps(dict(model=name,seed=seed,device=str(device),selected_epoch=epoch+1,parameter_count=sum(t.numel() for t in model.parameters()),metrics=m,elapsed_seconds=time.perf_counter()-started),indent=2))
        if epoch%10==0:print(name,epoch+1,'six_color',round(m['known_color_correct_fraction'],4),'seven_class',round(m['accuracy'],4),flush=True)
    (output/'history.json').write_text(json.dumps(history,indent=2));report=json.loads((output/'report.json').read_text());report['total_training_seconds']=time.perf_counter()-started;(output/'report.json').write_text(json.dumps(report,indent=2))
    print('finished',name,report['metrics']['known_color_correct_fraction'],flush=True)
    return report


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--dataset',type=Path,required=True);parser.add_argument('--output',type=Path,required=True);parser.add_argument('--models',nargs='+',choices=MODELS,default=list(MODELS));parser.add_argument('--epochs',type=int,default=100);parser.add_argument('--device',choices=['auto','cpu','mps'],default='auto');args=parser.parse_args();torch.set_num_threads(4)
    device='mps' if args.device=='auto' and torch.backends.mps.is_available() else ('cpu' if args.device=='auto' else args.device)
    arrays=prepare(args.dataset,args.output);print('split',len(arrays[1]),len(arrays[2]),'features',arrays[4].shape[1],flush=True)
    for name in args.models:train_model(name,arrays,args.output/name,args.epochs,device=device)
    reports=[json.loads(p.read_text()) for p in args.output.glob('*/report.json')];(args.output/'summary.json').write_text(json.dumps(sorted(reports,key=lambda r:r['metrics']['known_color_correct_fraction'],reverse=True),indent=2))


if __name__=='__main__':main()
