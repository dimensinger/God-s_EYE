"""Fixed loss derivatives and two diagnostic-only 64-sample fitting arms."""
import os
for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):os.environ[key]='1'
import json
import numpy as np
import torch
from torch.nn import functional as F
from tools.pose_speedup_v031.phase04_train import SetProposal
from tools.pose_speedup_v031.phase04_c1_train import tensors,losses
from tools.pose_speedup_v031.phase04_data import sources
from tools.pose_mixed_joint.geometry_adapter import geometry
from .common import OLD,RUN,CHECKPOINT,read,write,verify_parent

WEIGHTS=dict(correspondence=1.,periodic_angle=.2,projection=.1)

def tables(logits,angle,batch):
    X,Y,M,A,UV=batch;B,P=X.shape[:2];G=4;S=8
    classes=torch.zeros((B,P,15),dtype=torch.bool);classes[:,:,14]=True
    classes[:,:,:8]|=X[:,:,5:6].bool();classes[:,:,8:14]|=X[:,:,6:7].bool()
    logits=logits.masked_fill(~classes[:,:,None,:],-1e4)
    expanded=logits.permute(0,2,1,3)[:,:,None].expand(-1,-1,S,-1,-1)
    target=Y[:,None].expand(-1,G,-1,-1)
    ce=F.cross_entropy(expanded.reshape(-1,15),target.clamp(min=0).reshape(-1),reduction='none').reshape(B,G,S,P)
    ce=(ce*M[:,None,None]).sum(-1)/M.sum(1).clamp(min=1)[:,None,None]
    desired=torch.stack((torch.sin(4*A),torch.cos(4*A)),-1)
    angular=((angle[:,:,None]-desired[:,None])**2).mean((-1,-2))
    expected=torch.einsum('bpgk,bskd->bgspd',F.softmax(logits,-1)[...,:14],UV)
    valid=(Y>=0)&(Y<14)
    projection=(((expected-X[:,None,None,:,:2])**2).sum(-1)*valid[:,None]).sum(-1)/valid.sum(-1).clamp(min=1)[:,None]
    return dict(correspondence=ce,periodic_angle=angular,projection=projection,
                joint=ce+.2*angular+.1*projection)

def network():
    net=SetProposal();net.load_state_dict(torch.load(CHECKPOINT,map_location='cpu',weights_only=True));return net

def select_tiny(data):
    X,Y,M,A,UV=data
    deg=np.max(np.abs(np.degrees(A[:,0].numpy())),axis=1)
    bins=np.digitize(deg,[2.,10.,25.],right=True)
    centers=geometry().CENTERS_3D
    side_slots={i+8 for i,x in enumerate(centers) if abs(x[2])<1e-8}
    corners=geometry().get_dynamic_corners('z',0.,0.)
    pos={i for i,x in enumerate(corners) if x[2]>0};neg={i for i,x in enumerate(corners) if x[2]<0}
    info=[]
    for i in range(len(X)):
        known=set(Y[i,0][M[i]].tolist())
        info.append(dict(index=i,bin=int(bins[i]),max_angle_deg=float(deg[i]),
                         side_center=bool(known&side_slots),both_layers=bool(known&pos and known&neg)))
    selected=[];counts=[]
    for b in range(4):
        eligible=[r for r in info if r['bin']==b]
        eligible.sort(key=lambda r:(not(r['side_center'] and r['both_layers']),
                       not(b==3 and r['max_angle_deg']>=40),r['index']))
        chosen=eligible[:16];counts.append(len(chosen));selected.extend(r['index'] for r in chosen)
    for b in range(4):
        missing=16-counts[b]
        for r in sorted(info,key=lambda r:(abs(r['bin']-b),r['index'])):
            if missing<=0:break
            if r['index'] not in selected:selected.append(r['index']);missing-=1
    assert len(selected)==len(set(selected))==64
    write(RUN/'B0/tiny_selection.json',dict(indices=selected,natural_bin_counts=counts,
          samples=[info[i] for i in selected],seed=2026092611,source='train16384 only',diagnostic_only=True))
    return selected

def clean_inputs(batch,indices):
    X,Y,M,A,UV=[v.clone() for v in batch]
    wanted={int(i):position for position,i in enumerate(indices)};global_index=0;found=0
    for root in sources():
        with (root/'observations.jsonl').open(encoding='utf-8') as stream:
            for line in stream:
                if global_index in wanted:
                    record=json.loads(line);i=wanted[global_index]
                    box=np.asarray(record['observed_rois'][0]['roi']);size=np.maximum(box[2:]-box[:2],1.)
                    K=np.asarray(record['K']);valid=M[i]&(Y[i,0]>=0)&(Y[i,0]<14)
                    clean=UV[i,0,Y[i,0,valid]].numpy();xy=clean*size+box[:2]
                    X[i,valid,:2]=torch.from_numpy(clean)
                    X[i,valid,2:4]=torch.from_numpy(np.stack(((xy[:,0]-K[0,2])/K[0,0],(xy[:,1]-K[1,2])/K[1,1]),-1).astype(np.float32))
                    found+=1
                global_index+=1
    assert found==64
    return X,Y,M,A,UV

def metrics(net,batch):
    with torch.no_grad():
        loss,g,s=losses(net,batch,WEIGHTS);p,a=net(batch[0],batch[2]);n=torch.arange(len(g))
        classes=torch.zeros((*batch[0].shape[:2],15),dtype=torch.bool);classes[:,:,14]=True
        classes[:,:,:8]|=batch[0][:,:,5:6].bool();classes[:,:,8:14]|=batch[0][:,:,6:7].bool()
        p=p.masked_fill(~classes[:,:,None,:],-1e4)
        Y=batch[1][n,s];valid=batch[2];correct=(p[n,:,g].argmax(-1)==Y)&valid
        predicted=torch.atan2(a[n,g,:,0],a[n,g,:,1])/4
        target=batch[3][n,s]
        err=torch.abs((predicted-target+np.pi/4)%(np.pi/2)-np.pi/4)*180/np.pi
        nonzero=target.abs().max(-1).values>np.deg2rad(2)
        return dict(loss=float(loss),point_accuracy=float(correct.sum()/valid.sum()),
            nonzero_joint_median_deg=float(err.max(-1).values[nonzero].median()),
            nonzero_joint_le5=float((err.max(-1).values[nonzero]<=5).float().mean()),
            per_sample_joint_error_deg=err.max(-1).values.tolist(),group_usage=torch.bincount(g,minlength=4).tolist(),
            interpretation='training diagnostic: loss-selected whole group and symmetry')

def gradients(batch):
    net=network();p,a=net(batch[0],batch[2]);parts=tables(p,a,batch)
    pick=parts['joint'].detach().reshape(64,-1).argmin(1);g=pick//8;s=pick%8;n=torch.arange(64)
    loss,_,_=losses(net,batch,WEIGHTS)
    assert torch.allclose(loss,parts['joint'][n,g,s].mean(),atol=1e-7)
    targets=[a,*net.angle.parameters(),*net.point.parameters(),*net.local.parameters()]
    sizes=[1,len(list(net.angle.parameters())),len(list(net.point.parameters())),len(list(net.local.parameters()))]
    report={}
    for name,values in parts.items():
        grads=torch.autograd.grad(values[n,g,s].mean(),targets,retain_graph=True,allow_unused=True)
        offset=0;norms={}
        for key,count in zip(('angle_output','angle_head','correspondence_head','encoder'),sizes):
            tensors_g=grads[offset:offset+count];offset+=count
            norms[key]=float(sum(float(v.square().sum()) for v in tensors_g if v is not None)**.5)
        eps=1e-3;direction=torch.zeros_like(a);direction[0,g[0],0,0]=1.
        double_batch=tuple(t.double() if t.is_floating_point() else t for t in batch)
        plus=tables(p.detach().double(),a.detach().double()+eps*direction.double(),double_batch)[name][n,g,s].mean()
        minus=tables(p.detach().double(),a.detach().double()-eps*direction.double(),double_batch)[name][n,g,s].mean()
        finite=float((plus-minus)/(2*eps));analytic=0. if grads[0] is None else float(grads[0][0,g[0],0,0])
        report[name]=dict(norms=norms,finite_difference=finite,analytic=analytic,absolute_error=abs(finite-analytic),
                         angle_output_group_norms=[0.]*4 if grads[0] is None else grads[0].square().sum((0,2,3)).sqrt().tolist())
    write(RUN/'B0/gradient_checks.json',dict(parts=report,group_usage=torch.bincount(g,minlength=4).tolist(),
         fixed_group_and_symmetry_for_finite_difference=True,loss_table_matches_parent=True,
         old_projection_direct_angle_gradient_zero=report['projection']['norms']['angle_head']==0,
         diagnostic_only=True))

def main():
    verify_parent();torch.set_num_threads(1);torch.manual_seed(2026092611)
    data=tensors(OLD/'phase04/C1/train.npz');indices=select_tiny(data)
    batch=tuple(t[indices] for t in data);gradients(batch)
    results={}
    for arm,b in (('noisy',batch),('clean',clean_inputs(batch,indices))):
        destination=RUN/'B0/tiny_fit'/arm
        if (destination/'result.json').exists():
            result=read(destination/'result.json')
            if not (destination/'initial_unmasked_metric_record.json').exists():
                write(destination/'initial_unmasked_metric_record.json',result)
            net=network();result['initial']=dict(step=0,**metrics(net,b))
            net.load_state_dict(torch.load(destination/'diagnostic_only.pt',map_location='cpu',weights_only=True))
            result['final']=dict(step=2000,**metrics(net,b))
            result['metric_correction']='Apply the original class restrictions to correspondence accuracy; no retraining'
            write(destination/'result.json',result);results[arm]=result;continue
        torch.manual_seed(2026092611);net=network();opt=torch.optim.AdamW(net.parameters(),lr=1e-3,weight_decay=1e-4)
        history=[dict(step=0,**metrics(net,b))]
        for step in range(1,2001):
            opt.zero_grad(set_to_none=True);loss,_,_=losses(net,b,WEIGHTS);loss.backward();opt.step()
            if step%100==0:
                history.append(dict(step=step,**metrics(net,b)));write(destination/'curve.json',history)
                print('TINY',arm,step,history[-1]['loss'],flush=True)
        destination.mkdir(parents=True,exist_ok=True);torch.save(net.state_dict(),destination/'diagnostic_only.pt')
        results[arm]=dict(initial=history[0],final=history[-1],updates=2000,diagnostic_only=True)
        write(destination/'result.json',results[arm])
    write(RUN/'B0/tiny_fit_summary.json',results)

if __name__=='__main__':main()
