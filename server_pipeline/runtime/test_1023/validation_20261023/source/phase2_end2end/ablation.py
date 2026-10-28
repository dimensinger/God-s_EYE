"""混帧/时间尾段划分与架构、输入消融；预设实验矩阵，不按测试结果调参。"""
import argparse
import json
from pathlib import Path
import random
import time
import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader,TensorDataset
from core.pipeline.geometry_cache import digest_file,write_json
from .architectures import MODELS
from .model import loss_function
from .train import metrics
from .data import draw_net


def split_rows(rows,mode,seed=42):
    groups={v:sorted([i for i,r in enumerate(rows) if r['video']==v],key=lambda i:rows[i]['timestamp_s']) for v in sorted({r['video'] for r in rows})}
    tr,va,te,guard=[],[],[],[]
    rng=np.random.default_rng(seed)
    for video,ids in groups.items():
        if mode=='mixed':
            ids=rng.permutation(ids).tolist();n=len(ids);ntr=int(.7*n);nva=max(2,int(.15*n))
            tr+=ids[:ntr];va+=ids[ntr:ntr+nva];te+=ids[ntr+nva:]
        elif mode=='temporal':
            lo,hi=np.quantile([rows[i]['timestamp_s'] for i in ids],[.7,.85])
            for i in ids:
                t=rows[i]['timestamp_s']
                if t<lo-.5:tr.append(i)
                elif lo+.5<t<hi-.5:va.append(i)
                elif t>hi+.5:te.append(i)
                else:guard.append(i)
        else:raise ValueError(mode)
    sets=[set(x) for x in [tr,va,te,guard]]
    assert set.union(*sets)==set(range(len(rows)))
    assert sum(len(s) for s in sets)==len(rows)
    assert min(len(tr),len(va),len(te))>0
    hashes=[{rows[i]['image_sha256'] for i in ids} for ids in [tr,va,te]]
    assert not (hashes[0]&hashes[1] or hashes[0]&hashes[2] or hashes[1]&hashes[2])
    return tr,va,te,guard


def copy_score(copied,y):
    known=y!=7;noncenter=np.ones(54,bool);noncenter[[4,13,22,31,40,49]]=False
    return dict(noncenter_color_agreement=float(((copied==y)&known&noncenter).sum()/(known&noncenter).sum()),
                known_color_agreement=float(((copied==y)&known).sum()/known.sum()),
                copied_known_coverage=float(((copied!=7)&known).sum()/known.sum()))


def experiment(a):
    torch.set_num_threads(4);cv2.setNumThreads(1)
    random.seed(a.seed);np.random.seed(a.seed);torch.manual_seed(a.seed)
    manifest=json.loads((a.dataset/'dataset.json').read_text());assert manifest['complete']
    rows=manifest['samples'];tr,va,te,guard=split_rows(rows,a.split,a.split_seed)
    a.output.mkdir(parents=True,exist_ok=False)
    write_json(a.output/'split.json',dict(mode=a.split,split_seed=a.split_seed,
        **{k:[rows[i]['id'] for i in ids] for k,ids in [('train',tr),('validation',va),('test',te),('guard',guard)]}))
    auxiliary=None
    if a.input!='full192':
        auxiliary=json.loads((a.inputs/'inputs.json').read_text());assert auxiliary['complete']
        assert auxiliary['dataset_sha256']==digest_file(a.dataset/'dataset.json')
    images=[]
    for row in rows:
        if auxiliary:
            rec=auxiliary['records'][row['id']][a.input];path=a.inputs/rec['path'];expected=rec['sha256']
        else:path=a.dataset/row['image'];expected=row['image_sha256']
        assert digest_file(path)==expected
        images.append(cv2.cvtColor(cv2.imread(str(path)),cv2.COLOR_BGR2RGB).transpose(2,0,1))
    x=torch.from_numpy(np.stack(images)).float()/255
    y=torch.tensor([r['labels'] for r in rows]);confidence=torch.tensor([r['confidence'] for r in rows])
    device=torch.device(a.device);net=MODELS[a.arch]().to(device)
    loader=DataLoader(TensorDataset(x[tr],y[tr],confidence[tr]),batch_size=24,shuffle=True)
    optimizer=torch.optim.AdamW(net.parameters(),lr=.001,weight_decay=.01)
    scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,a.epochs)
    def predict(ids,zero=False):
        net.eval();p,v=[],[]
        with torch.inference_mode():
            for start in range(0,len(ids),32):
                image=x[ids[start:start+32]].to(device)
                logits,visible=net(torch.zeros_like(image) if zero else image)
                p.append(logits.softmax(-1).cpu().numpy());v.append(visible.sigmoid().cpu().numpy())
        return np.concatenate(p),np.concatenate(v)
    history=[];best=-1;started=time.perf_counter()
    for epoch in range(1,a.epochs+1):
        net.train();total=0
        for image,label,conf in loader:
            image,label,conf=image.to(device),label.to(device),conf.to(device)
            image=(image*(.85+.3*torch.rand(len(image),1,1,1,device=device))).clamp(0,1)
            optimizer.zero_grad(set_to_none=True);c,v=net(image)
            loss=loss_function(c,v,label,conf);loss.backward();optimizer.step();total+=loss.item()*len(image)
        scheduler.step();pv,vv=predict(va);score=metrics(pv,vv,y[va].numpy())['noncenter_color_agreement']
        history.append(dict(epoch=epoch,train_loss=total/len(tr),validation_noncenter=score))
        if score>best:
            best=score;selected=epoch
            torch.save(dict(state_dict={k:v.cpu().clone() for k,v in net.state_dict().items()},arch=a.arch,
                input_variant=a.input,input_size=x.shape[-1],face_order='URFDLB',unknown=7,selected_epoch=epoch),a.output/'best.pt')
        if epoch==1 or epoch%10==0:print(a.output.name,epoch,round(total/len(tr),4),round(score,4),flush=True)
    checkpoint=torch.load(a.output/'best.pt',map_location=device,weights_only=False)
    net.load_state_dict(checkpoint['state_dict'])
    pv,vv=predict(va);truth=y[va].numpy()!=7
    threshold=float(max(np.arange(.1,.91,.05),key=lambda t:2*((vv>=t)&truth).sum()/max(1,(vv>=t).sum()+truth.sum())))
    checkpoint['acceptance_threshold']=threshold;torch.save(checkpoint,a.output/'best.pt')
    pt,vt=predict(te);pr,vr=predict(tr);yz=y[te].numpy()
    # 空白图与置乱图是输入依赖诊断，不用于选权重或阈值。
    pzero,vzero=predict(te,zero=True)
    shuffled=np.random.default_rng(2026).permutation(len(te))
    nearest_time=[];nearest_image=[];distances=[]
    features=torch.nn.functional.adaptive_avg_pool2d(x,(24,24)).flatten(1).numpy()
    for i in te:
        same=[j for j in tr if rows[j]['video']==rows[i]['video']]
        nearest_time.append(min(same,key=lambda j:abs(rows[j]['timestamp_s']-rows[i]['timestamp_s'])))
        distances.append(min(abs(rows[j]['timestamp_s']-rows[i]['timestamp_s']) for j in same))
        nearest_image.append(tr[int(np.argmin(((features[tr]-features[i])**2).mean(1)))])
    majority=[]
    for j in range(54):
        values=y[tr,j].numpy();majority.append(int(np.bincount(values[values!=7],minlength=6).argmax()))
    report=dict(arch=a.arch,input=a.input,split=a.split,seed=a.seed,split_seed=a.split_seed,
        train=len(tr),validation=len(va),test=len(te),guard=len(guard),epochs=a.epochs,selected_epoch=selected,
        parameters=sum(p.numel() for p in net.parameters()),seconds=time.perf_counter()-started,device=str(device),
        threshold=threshold,dataset_sha256=digest_file(a.dataset/'dataset.json'),checkpoint_sha256=digest_file(a.output/'best.pt'),
        input_manifest=None if auxiliary is None else str((a.inputs/'inputs.json').resolve()),
        input_manifest_sha256=None if auxiliary is None else digest_file(a.inputs/'inputs.json'),
        train_metrics=metrics(pr,vr,y[tr].numpy(),threshold),validation_metrics=metrics(pv,vv,y[va].numpy(),threshold),
        test_metrics=metrics(pt,vt,yz,threshold),
        per_video={v:metrics(pt[[rows[i]['video']==v for i in te]],vt[[rows[i]['video']==v for i in te]],yz[[rows[i]['video']==v for i in te]],threshold) for v in sorted({rows[i]['video'] for i in te})},
        black_input_metrics=metrics(pzero,vzero,yz,threshold),shuffled_input_metrics=metrics(pt[shuffled],vt[shuffled],yz,threshold),
        nearest_time_baseline=copy_score(y[nearest_time].numpy(),yz),nearest_image_baseline=copy_score(y[nearest_image].numpy(),yz),
        position_prior_baseline=copy_score(np.tile(majority,(len(te),1)),yz),
        nearest_training_seconds=dict(min=float(np.min(distances)),median=float(np.median(distances)),max=float(np.max(distances))),
        limitation='Pipeline pseudo-label agreement. Mixed-frame scores are within-video interpolation, NOT unseen-video generalization. Crop192 requires segmentation localization.')
    np.savez_compressed(a.output/'test_predictions.npz',probabilities=pt,acceptance=vt,labels=yz,ids=np.array([rows[i]['id'] for i in te]))
    panels=[]
    for k in np.linspace(0,len(te)-1,min(6,len(te)),dtype=int):
        pred=pt[k].argmax(-1);pred[vt[k]<threshold]=7
        im=cv2.cvtColor((x[te[k]].numpy().transpose(1,2,0)*255).astype(np.uint8),cv2.COLOR_RGB2BGR)
        panels.append(np.hstack([cv2.resize(im,(216,216)),draw_net(yz[k]),draw_net(pred)]))
    banner=np.full((35,792,3),240,np.uint8)
    for label,start in [('Input',10),('Teacher',225),('Student',515)]:cv2.putText(banner,label,(start,24),cv2.FONT_HERSHEY_SIMPLEX,.6,(20,20,20),1)
    cv2.imwrite(str(a.output/'comparison.jpg'),np.vstack([banner,*panels]))
    write_json(a.output/'history.json',history);write_json(a.output/'report.json',report)
    print('DONE',a.output.name,'test_noncenter',report['test_metrics']['noncenter_color_agreement'],flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--inputs',type=Path);p.add_argument('--input',choices=['full192','full384','crop192'],default='full192')
    p.add_argument('--arch',choices=list(MODELS),default='cnn');p.add_argument('--split',choices=['mixed','temporal'],required=True)
    p.add_argument('--seed',type=int,default=42);p.add_argument('--split-seed',type=int,default=42)
    p.add_argument('--epochs',type=int,default=60);p.add_argument('--device',default='cpu')
    experiment(p.parse_args())
