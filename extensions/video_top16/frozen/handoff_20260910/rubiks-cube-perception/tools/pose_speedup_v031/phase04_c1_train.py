"""C1: same network and optimizer, symmetry-consistent full-sample training loss."""
import json
import os
import random
import time
import numpy as np
import torch
from torch.nn import functional as F

from .phase00 import RUN
from .phase01 import write
from .phase04_train import SetProposal

OUT=RUN/'phase04/C1'
BASE=RUN.parent.parent.parent/'configs/pose_speedup_v031/phase04.json'


def tensors(path):
    with np.load(path) as data:
        return tuple(torch.from_numpy(data[k].copy()) for k in ('X','Y','mask','angles','template_uv'))


def losses(net,batch,weights):
    X,Y,M,A,UV=batch
    B,P=X.shape[:2];G=net.groups;S=Y.shape[1]
    logits,angle=net(X,M)
    classes=torch.zeros((B,P,15),dtype=torch.bool,device=X.device)
    classes[:,:,14]=True
    classes[:,:,:8]|=X[:,:,5:6].bool()
    classes[:,:,8:14]|=X[:,:,6:7].bool()
    logits=logits.masked_fill(~classes[:,:,None,:],-1e4)
    ce_logits=logits.permute(0,2,1,3)[:,:,None].expand(-1,-1,S,-1,-1)
    targets=Y[:,None].expand(-1,G,-1,-1)
    ce=F.cross_entropy(ce_logits.reshape(-1,15),targets.clamp(min=0).reshape(-1),
                       reduction='none').reshape(B,G,S,P)
    ce=(ce*M[:,None,None,:]).sum(-1)/M.sum(1).clamp(min=1)[:,None,None]
    desired=torch.stack((torch.sin(4*A),torch.cos(4*A)),-1)
    angular=((angle[:,:,None]-desired[:,None])**2).mean((-1,-2))
    probability=F.softmax(logits,-1)[...,:14]
    expected=torch.einsum('bpgk,bskd->bgspd',probability,UV)
    matched=(Y>=0)&(Y<14)
    projection=(((expected-X[:,None,None,:,:2])**2).sum(-1)*matched[:,None]).sum(-1)
    projection=projection/matched.sum(-1).clamp(min=1)[:,None,:]
    total=weights['correspondence']*ce+weights['periodic_angle']*angular+weights['projection']*projection
    best_sym,sym=total.min(2)
    best,group=best_sym.min(1)
    chosen_sym=sym.gather(1,group[:,None]).squeeze(1)
    return best.mean(),group,chosen_sym


def epoch(net,data,opt,weights,batch_size,rng):
    n=len(data[0]);order=torch.randperm(n,generator=rng) if opt else torch.arange(n)
    total=0.;group_usage=np.zeros(4,np.int64);sym_usage=np.zeros(8,np.int64)
    net.train(opt is not None)
    for start in range(0,n,batch_size):
        index=order[start:start+batch_size]
        batch=tuple(t[index] for t in data)
        with torch.set_grad_enabled(opt is not None):
            loss,group,sym=losses(net,batch,weights)
            if opt:
                opt.zero_grad(set_to_none=True);loss.backward();opt.step()
        total+=float(loss.detach())*len(index)
        group_usage+=np.bincount(group.detach().numpy(),minlength=4)
        sym_usage+=np.bincount(sym.detach().numpy(),minlength=8)
    return dict(loss=total/n,group_usage=group_usage.tolist(),symmetry_usage=sym_usage.tolist())


def main():
    cfg=json.loads(BASE.read_text())
    torch.set_num_threads(min(4,os.cpu_count() or 1))
    seed=cfg['initialization_seed']
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    rng=torch.Generator().manual_seed(seed)
    train=tensors(OUT/'train.npz');tune=tensors(OUT/'tune.npz')
    net=SetProposal(cfg['width'],cfg['hypotheses'])
    params=sum(p.numel() for p in net.parameters())
    opt=torch.optim.AdamW(net.parameters(),lr=cfg['learning_rate'],weight_decay=cfg['weight_decay'])
    history=[];best=float('inf');best_epoch=0;begin=time.perf_counter()
    for number in range(1,cfg['max_epochs']+1):
        training=epoch(net,train,opt,cfg['loss_weights'],cfg['batch_size'],rng)
        validation=epoch(net,tune,None,cfg['loss_weights'],cfg['batch_size'],rng)
        history.append(dict(epoch=number,train=training,tune=validation,elapsed_s=time.perf_counter()-begin))
        write(OUT/'learning_curve.json',history)
        torch.save(net.state_dict(),OUT/'last.pt')
        if number in (20,40,60,80):
            (OUT/'checkpoints').mkdir(parents=True,exist_ok=True)
            torch.save(net.state_dict(),OUT/'checkpoints'/f'epoch_{number:02d}.pt')
        if validation['loss']<best-1e-6:
            best=validation['loss'];best_epoch=number
            torch.save(net.state_dict(),OUT/'best.pt')
        if number-best_epoch>=cfg['patience_tune_evaluations']:break
    write(OUT/'train_summary.json',dict(parameters=params,epochs=len(history),
          best_epoch=best_epoch,best_tune_loss=best,seed=seed,
          train_rows=len(train[0]),tune_rows=len(tune[0]),elapsed_s=time.perf_counter()-begin,
          last_group_usage=history[-1]['train']['group_usage'],
          last_symmetry_usage=history[-1]['train']['symmetry_usage'],
          best_checkpoint=str(OUT/'best.pt'),last_checkpoint=str(OUT/'last.pt'),
          single_change='whole-sample symmetry minimum in joint training loss',
          heldout192_read=False,dev64_read=False))

if __name__=='__main__':main()
