"""小型RGB+mask七类模型；完整500/类数据集后才训练，按视频留出测试。"""
import argparse,json,random,time,hashlib,sys
from pathlib import Path
from collections import Counter
import numpy as np,cv2
import torch
from torch import nn
from torch.utils.data import Dataset,DataLoader
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
NAMES=['white','yellow','green','blue','red','orange','uncertain']

class PatchDataset(Dataset):
    def __init__(self,root,rows,augment=False,size=64):self.root=root;self.rows=rows;self.augment=augment;self.size=size
    def __len__(self):return len(self.rows)
    def __getitem__(self,index):
        row=self.rows[index];rgb=cv2.imread(str(self.root/row['image']))[:,:,::-1].copy();mask=cv2.imread(str(self.root/row['mask']),0)
        h,w=rgb.shape[:2];scale=min(self.size/w,self.size/h);nw,nh=max(1,round(w*scale)),max(1,round(h*scale));rgb=cv2.resize(rgb,(nw,nh),interpolation=cv2.INTER_AREA).astype(np.float32)/255.;mask=cv2.resize(mask,(nw,nh),interpolation=cv2.INTER_NEAREST).astype(np.float32)/255.
        if self.augment:
            # 不改变色相，以适度曝光/饱和度变化模拟成像差异。
            rgb=rgb*random.uniform(.8,1.2);gray=rgb.mean(axis=2,keepdims=True);rgb=gray+(rgb-gray)*random.uniform(.85,1.15);rgb=np.clip(rgb,0,1)
            if random.random()<.5:rgb=np.fliplr(rgb).copy();mask=np.fliplr(mask).copy()
        canvas=np.zeros((self.size,self.size,4),np.float32);x=(self.size-nw)//2;y=(self.size-nh)//2;canvas[y:y+nh,x:x+nw,:3]=rgb;canvas[y:y+nh,x:x+nw,3]=mask
        return torch.from_numpy(canvas.transpose(2,0,1).copy()),NAMES.index(row['label'])

class SmallColorNet(nn.Module):
    def __init__(self):
        super().__init__();layers=[nn.Conv2d(4,16,3,2,1,bias=False),nn.BatchNorm2d(16),nn.SiLU()]
        for a,b in [(16,32),(32,48),(48,64)]:layers.extend([nn.Conv2d(a,a,3,2,1,groups=a,bias=False),nn.BatchNorm2d(a),nn.SiLU(),nn.Conv2d(a,b,1,bias=False),nn.BatchNorm2d(b),nn.SiLU()])
        self.features=nn.Sequential(*layers);self.pool=nn.AdaptiveAvgPool2d(1);self.classifier=nn.Linear(64,7)
    def forward(self,x):return self.classifier(self.pool(self.features(x)).flatten(1))

def predict(model,loader,device):
    model.eval();matrix=np.zeros((7,7),int);rows=[]
    with torch.no_grad():
        for images,targets in loader:
            logits=model(images.to(device));prob=logits.softmax(1).cpu().numpy();pred=prob.argmax(1)
            for truth,guess,p in zip(targets.numpy(),pred,prob):matrix[truth,guess]+=1;rows.append(dict(truth=int(truth),prediction=int(guess),probabilities=p.tolist()))
    true=matrix.sum(axis=1);recall=np.divide(matrix.diagonal(),true,out=np.zeros(7,float),where=true>0)
    return dict(total=int(matrix.sum()),accuracy=float(matrix.trace()/max(1,matrix.sum())),macro_recall=float(recall[true>0].mean()),per_class_recall=recall.tolist(),confusion=matrix.tolist(),red_as_orange=int(matrix[4,5]),orange_as_red=int(matrix[5,4]),known_color_coverage=float(matrix[:6,:6].sum()/max(1,matrix[:6].sum())),known_color_accuracy=float(np.trace(matrix[:6,:6])/max(1,matrix[:6,:6].sum()))),rows

def split_source(rows,source):
    source_rows=[r for r in rows if r['video']==source];blocks=sorted({int(r['timestamp_s']//1.0) for r in source_rows});rng=random.Random(42);rng.shuffle(blocks);validation=set(blocks[:max(1,len(blocks)//5)])
    val=[r for r in source_rows if int(r['timestamp_s']//1.0) in validation]
    train=[r for r in source_rows if int(r['timestamp_s']//1.0) not in validation and all(abs(r['timestamp_s']-b)>.12 and abs(r['timestamp_s']-(b+1))>.12 for b in validation)]
    assert not set(r['id'] for r in train)&set(r['id'] for r in val)
    return train,val,validation

def train_fold(root,rows,source,target,output,epochs,device):
    train,val,blocks=split_source(rows,source);test=[r for r in rows if r['video']==target]
    if not train or not val or not test:raise ValueError('empty train/validation/test split')
    counts=Counter(r['label'] for r in train)
    if len(counts)!=7:raise ValueError(f'source video misses classes: {counts}')
    output.mkdir(parents=True,exist_ok=True);model=SmallColorNet().to(device)
    optimizer=torch.optim.AdamW(model.parameters(),lr=.002,weight_decay=.0001);scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,epochs)
    weights=torch.tensor([len(train)/(7*counts[n]) for n in NAMES],dtype=torch.float32,device=device);criterion=nn.CrossEntropyLoss(weight=weights)
    loaders={name:DataLoader(PatchDataset(root,split,name=='train'),batch_size=64,shuffle=name=='train',num_workers=0) for name,split in [('train',train),('val',val),('test',test)]}
    best=-1;log=[];started=time.perf_counter()
    for epoch in range(epochs):
        model.train();loss_sum=0
        for images,labels in loaders['train']:
            optimizer.zero_grad(set_to_none=True);loss=criterion(model(images.to(device)),labels.to(device));loss.backward();optimizer.step();loss_sum+=float(loss.item())*len(labels)
        scheduler.step();metrics,_=predict(model,loaders['val'],device);row=dict(epoch=epoch+1,loss=loss_sum/len(train),validation_accuracy=metrics['accuracy'],validation_macro_recall=metrics['macro_recall']);log.append(row)
        if metrics['macro_recall']>best:
            best=metrics['macro_recall'];torch.save(dict(state_dict=model.state_dict(),classes=NAMES,parameter_count=sum(p.numel() for p in model.parameters()),input='RGB+facelet_mask',size=64,selected_epoch=epoch+1),output/'best.pt')
        if epoch%5==0:print(source,'->',target,row,flush=True)
    checkpoint=torch.load(output/'best.pt',map_location=device,weights_only=False);model.load_state_dict(checkpoint['state_dict']);metrics,predictions=predict(model,loaders['test'],device)
    for row,prediction in zip(test,predictions):prediction.update(id=row['id'],image=row['image'])
    report=dict(source_video=source,target_video=target,train_count=len(train),validation_count=len(val),test_count=len(test),train_class_counts=dict(counts),validation_blocks=sorted(blocks),selected_epoch=checkpoint['selected_epoch'],parameter_count=checkpoint['parameter_count'],training_seconds=time.perf_counter()-started,device=str(device),metrics=metrics)
    for name,data in [('report.json',report),('history.json',log),('test_predictions.json',predictions),('split.json',dict(train=[r['id'] for r in train],validation=[r['id'] for r in val],test=[r['id'] for r in test]))]:(output/name).write_text(json.dumps(data,ensure_ascii=False,indent=2))
    return report

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--dataset',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--epochs',type=int,default=40);args=p.parse_args()
    dataset=json.loads((args.dataset/'dataset.json').read_text());rows=dataset['samples'];counts=Counter(r['label'] for r in rows)
    if any(counts[n]!=500 for n in NAMES):raise ValueError(f'requires exactly 500 reviewed real images per class: {counts}')
    assert len({r['sha256'] for r in rows})==3500
    random.seed(42);np.random.seed(42);torch.manual_seed(42);torch.set_num_threads(4);device=torch.device('mps' if torch.backends.mps.is_available() else 'cpu')
    reports=[]
    for source,target in [('IMG_1912','finaltest'),('finaltest','IMG_1912')]:reports.append(train_fold(args.dataset,rows,source,target,args.output/f'{source}_to_{target}',args.epochs,device))
    args.output.mkdir(parents=True,exist_ok=True);(args.output/'summary.json').write_text(json.dumps(reports,ensure_ascii=False,indent=2))
if __name__=='__main__':main()
