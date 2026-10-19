"""留一视频评估；仅在训练视频的隔离时间尾段选择epoch和弃权阈值。"""
import argparse
import json
from pathlib import Path
import random
import time
import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader,TensorDataset
from .model import CubeNet,loss_function
from .data import draw_net
from core.pipeline.geometry_cache import digest_file,write_json


def partition(rows,heldout):
    train,val,test,guard=[],[],[],[]
    videos=sorted({r['video'] for r in rows})
    boundaries={v: max(r['timestamp_s'] for r in rows if r['video']==v)*.8 for v in videos}
    for i,r in enumerate(rows):
        t=r['timestamp_s'];cut=boundaries[r['video']]
        if r['video']==heldout:test.append(i)
        elif t<cut-1:train.append(i)
        elif t>cut+1:val.append(i)
        else:guard.append(i)
    if min(len(train),len(val),len(test))==0:raise ValueError('划分存在空集，不能训练或评估')
    hashes=[{rows[i]['image_sha256'] for i in ids} for ids in [train,val,test]]
    if any(hashes[i]&hashes[j] for i,j in [(0,1),(0,2),(1,2)]):raise ValueError('跨划分重复像素输入')
    return train,val,test,guard

def metrics(prob,acceptance,y,threshold=.5):
    pred=prob.argmax(-1);known=y!=7;accept=acceptance>=threshold
    eligible=known&accept;correct=(pred==y)&eligible
    noncenter=np.ones(54,bool);noncenter[[4,13,22,31,40,49]]=False
    def ratio(n,d):return float(n/d) if d else None
    return dict(teacher_known=int(known.sum()),predicted_known=int(accept.sum()),
        color_agreement_on_teacher_known=ratio(((pred==y)&known).sum(),known.sum()),
        noncenter_color_agreement=ratio(((pred==y)&known&noncenter).sum(),(known&noncenter).sum()),
        selective_color_agreement=ratio(correct.sum(),eligible.sum()),
        teacher_known_coverage=ratio(eligible.sum(),known.sum()),
        joint_correct_recall=ratio(correct.sum(),known.sum()),
        acceptance_precision=ratio(eligible.sum(),accept.sum()),
        unknown_false_acceptance=ratio((accept&~known).sum(),(~known).sum()),
        whole_observed_net_correct=float(np.all((pred==y)|~known,axis=1).mean()),
        per_color=[dict(color=c,count=int((y==c).sum()),agreement=ratio(((pred==c)&(y==c)).sum(),(y==c).sum())) for c in range(6)])

def train(a):
    torch.set_num_threads(4);cv2.setNumThreads(1)
    random.seed(a.seed);np.random.seed(a.seed);torch.manual_seed(a.seed)
    manifest=json.loads((a.dataset/'dataset.json').read_text())
    if not manifest['complete']:raise ValueError('数据集未完成')
    rows=manifest['samples'];tr,va,te,guard=partition(rows,a.heldout)
    for row in rows:
        if digest_file(a.dataset/row['image']) != row['image_sha256']:
            raise ValueError('样本图像摘要不匹配: '+row['id'])
    a.output.mkdir(parents=True,exist_ok=False)
    write_json(a.output/'split.json',dict(train=[rows[i]['id'] for i in tr],validation=[rows[i]['id'] for i in va],test=[rows[i]['id'] for i in te],guard=[rows[i]['id'] for i in guard],dataset_sha256=digest_file(a.dataset/'dataset.json')))
    x=torch.from_numpy(np.stack([cv2.cvtColor(cv2.imread(str(a.dataset/r['image'])),cv2.COLOR_BGR2RGB).transpose(2,0,1) for r in rows])).float()/255
    y=torch.tensor([r['labels'] for r in rows]);confidence=torch.tensor([r['confidence'] for r in rows])
    loader=DataLoader(TensorDataset(x[tr],y[tr],confidence[tr]),batch_size=a.batch,shuffle=True)
    device=torch.device(a.device);net=CubeNet().to(device)
    optimizer=torch.optim.AdamW(net.parameters(),lr=.001,weight_decay=.01)
    scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,a.epochs)
    def predict(ids):
        net.eval();p,v=[],[]
        with torch.inference_mode():
            for start in range(0,len(ids),64):
                logits,visible=net(x[ids[start:start+64]].to(device))
                p.append(logits.softmax(-1).cpu().numpy());v.append(visible.sigmoid().cpu().numpy())
        return np.concatenate(p),np.concatenate(v)
    best=-1;history=[];started=time.perf_counter()
    for epoch in range(1,a.epochs+1):
        net.train();loss_sum=0
        for image,label,conf in loader:
            image,label,conf=image.to(device),label.to(device),conf.to(device)
            # 曝光轻增强，不翻转几何与颜色身份，不使用教师ROI。
            image=(image*(.85+.3*torch.rand(len(image),1,1,1,device=device))).clamp(0,1)
            optimizer.zero_grad(set_to_none=True)
            logits,visible=net(image);loss=loss_function(logits,visible,label,conf)
            loss.backward();optimizer.step();loss_sum+=loss.item()*len(image)
        scheduler.step();p,v=predict(va);m=metrics(p,v,y[va].numpy())
        history.append(dict(epoch=epoch,loss=loss_sum/len(tr),validation=m))
        score=m['noncenter_color_agreement']
        if score>best:
            best=score;selected=epoch
            torch.save(dict(state_dict={k:t.cpu().clone() for k,t in net.state_dict().items()},input_size=manifest['size'],face_order='URFDLB',unknown=7,selected_epoch=epoch,seed=a.seed),a.output/'best.pt')
        if epoch==1 or epoch%5==0:print(a.heldout,epoch,'loss',round(loss_sum/len(tr),4),'val_noncenter',round(score,4),flush=True)
    ck=torch.load(a.output/'best.pt',map_location=device,weights_only=False);net.load_state_dict(ck['state_dict'])
    pv,vv=predict(va)
    # 阈值只使用验证集，目标为已知/未知二值F1；色彩精度另报。
    truth=y[va].numpy()!=7
    candidates=np.arange(.1,.91,.05)
    threshold=float(max(candidates,key=lambda t:2*((vv>=t)&truth).sum()/max(1,(vv>=t).sum()+truth.sum())))
    ck['acceptance_threshold']=threshold;torch.save(ck,a.output/'best.pt')
    pt,vt=predict(te);yt=y[te].numpy()
    majority=[]
    for j in range(54):
        known=y[tr,j].numpy();known=known[known!=7]
        majority.append(int(np.bincount(known,minlength=6).argmax()))
    prior=np.eye(6)[np.tile(majority,(len(te),1))]
    # 逐视频仅汇报测试结果；训练视频时间尾段用于选择，不称作独立测试。
    report=dict(heldout=a.heldout,train=len(tr),validation=len(va),test=len(te),guard=len(guard),
                selected_epoch=selected,epochs=a.epochs,seed=a.seed,device=str(device),seconds=time.perf_counter()-started,
                parameters=sum(p.numel() for p in net.parameters()),threshold=threshold,
                validation_metrics=metrics(pv,vv,y[va].numpy(),threshold),test_metrics=metrics(pt,vt,yt,threshold),
                position_prior_baseline=metrics(prior,np.ones_like(vt),yt),
                limitation='Teacher agreement, NOT independently annotated truth accuracy. Teacher color model has seen these source videos; only student split is held out.')
    report['dataset_sha256']=digest_file(a.dataset/'dataset.json')
    report['checkpoint_sha256']=digest_file(a.output/'best.pt')
    np.savez_compressed(a.output/'test_predictions.npz',probabilities=pt,acceptance=vt,labels=yt,ids=np.array([rows[i]['id'] for i in te]))
    # 原图、教师展开图、学生展开图同排；按固定间隔选，不挑最好案例。
    strips=[]
    for k in np.linspace(0,len(te)-1,min(8,len(te)),dtype=int):
        predicted=pt[k].argmax(-1);predicted[vt[k]<threshold]=7
        source=cv2.imread(str(a.dataset/rows[te[k]]['image']))
        strips.append(np.hstack([cv2.resize(source,(216,216)),draw_net(yt[k]),draw_net(predicted)]))
    cv2.imwrite(str(a.output/'predictions.jpg'),np.vstack(strips))
    write_json(a.output/'history.json',history);write_json(a.output/'report.json',report)
    print(json.dumps(report),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--heldout',required=True);p.add_argument('--epochs',type=int,default=40)
    p.add_argument('--batch',type=int,default=32);p.add_argument('--seed',type=int,default=42)
    p.add_argument('--device',default='cpu');train(p.parse_args())
