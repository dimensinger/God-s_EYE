"""Single preregistered CPU training run for the C0 point-set proposer."""
from __future__ import annotations

import json
import math
import os
import random
import time
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .phase00 import RUN
from .phase01 import write

OUT=RUN/'phase04/C0'
CONFIG=RUN.parent.parent.parent/'configs/pose_speedup_v031/phase04.json'


class SetProposal(nn.Module):
    def __init__(self,width=64,groups=4):
        super().__init__()
        self.local=nn.Sequential(nn.Linear(11,width),nn.ReLU(),
                                 nn.Linear(width,width),nn.ReLU())
        self.point=nn.Sequential(nn.Linear(3*width,width),nn.ReLU(),nn.Linear(width,groups*15))
        self.angle=nn.Sequential(nn.Linear(2*width,width),nn.ReLU(),nn.Linear(width,groups*4))
        self.groups=groups

    def forward(self,x,mask):
        z=self.local(x)*mask[...,None]
        mean=z.sum(1)/mask.sum(1).clamp(min=1)[:,None]
        maximum=z.masked_fill(~mask[...,None],-1e4).max(1).values
        maximum=torch.where(mask.any(1)[:,None],maximum,torch.zeros_like(maximum))
        global_z=torch.cat((mean,maximum),-1)
        point=self.point(torch.cat((z,global_z[:,None,:].expand(-1,x.shape[1],-1)),-1))
        return point.reshape(x.shape[0],x.shape[1],self.groups,15),\
               self.angle(global_z).reshape(x.shape[0],self.groups,2,2)


def tensors(path):
    with np.load(path) as d:
        return tuple(torch.from_numpy(d[k].copy()) for k in ('X','Y','mask','angles','template_uv'))


def losses(net,batch,weights):
    X,Y,M,A,UV=batch
    logits,angle=net(X,M)
    class_mask=torch.zeros((X.shape[0],X.shape[1],15),dtype=torch.bool,device=X.device)
    class_mask[:,:,14]=True
    class_mask[:,:,:8]|=X[:,:,5:6].bool()
    class_mask[:,:,8:14]|=X[:,:,6:7].bool()
    logits=logits.masked_fill(~class_mask[:,:,None,:],-1e4)
    targets=Y.clamp(min=0)
    ce=F.cross_entropy(logits.permute(0,2,3,1).reshape(-1,15,X.shape[1]),
                       targets[:,None,:].expand(-1,net.groups,-1).reshape(-1,X.shape[1]),
                       reduction='none').reshape(X.shape[0],net.groups,X.shape[1])
    valid=M[:,None,:]
    ce=(ce*valid).sum(-1)/valid.sum(-1).clamp(min=1)
    target_angle=torch.stack((torch.sin(4*A),torch.cos(4*A)),-1)
    angle_loss=((angle-target_angle[:,None])**2).mean((-1,-2))
    probability=F.softmax(logits,-1)[...,:14]
    expected=torch.einsum('bpgs,bsc->bpgc',probability,UV)
    observed=X[:,:,:2]
    matched=(Y<14)&M
    projection=(((expected-observed[:,:,None,:])**2).sum(-1)*matched[:,:,None]).sum(1)
    projection=projection/matched.sum(1).clamp(min=1)[:,None]
    total=weights['correspondence']*ce+weights['periodic_angle']*angle_loss+weights['projection']*projection
    best,group=total.min(1)
    return best.mean(),group,dict(correspondence=float(ce.detach().mean()),
                                  periodic_angle=float(angle_loss.detach().mean()),
                                  projection=float(projection.detach().mean()))


def run_epoch(net,data,optimizer,weights,batch_size,rng):
    n=len(data[0]); order=torch.randperm(n,generator=rng) if optimizer else torch.arange(n)
    total=0.;usage=np.zeros(net.groups,np.int64);components=[]
    net.train(optimizer is not None)
    for start in range(0,n,batch_size):
        indices=order[start:start+batch_size]
        batch=tuple(t[indices] for t in data)
        with torch.set_grad_enabled(optimizer is not None):
            loss,group,parts=losses(net,batch,weights)
            if optimizer is not None:
                optimizer.zero_grad(set_to_none=True);loss.backward();optimizer.step()
        total+=float(loss.detach())*len(indices)
        usage+=np.bincount(group.detach().numpy(),minlength=net.groups)
        components.append(parts)
    return dict(loss=total/n,group_usage=usage.tolist(),
                components={k:float(np.mean([row[k] for row in components])) for k in components[0]})


def main():
    cfg=json.loads(CONFIG.read_text())
    torch.set_num_threads(min(4,os.cpu_count() or 1))
    seed=cfg['initialization_seed']
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    rng=torch.Generator().manual_seed(seed)
    train=tensors(OUT/'train.npz');tune=tensors(OUT/'tune.npz')
    net=SetProposal(cfg['width'],cfg['hypotheses'])
    parameters=sum(p.numel() for p in net.parameters())
    if parameters>cfg['max_parameters']:
        raise RuntimeError(f'Parameter budget exceeded: {parameters}')
    optimizer=torch.optim.AdamW(net.parameters(),lr=cfg['learning_rate'],weight_decay=cfg['weight_decay'])
    history=[];best=float('inf');best_epoch=0;started=time.perf_counter()
    for epoch in range(1,cfg['max_epochs']+1):
        train_row=run_epoch(net,train,optimizer,cfg['loss_weights'],cfg['batch_size'],rng)
        tune_row=run_epoch(net,tune,None,cfg['loss_weights'],cfg['batch_size'],rng)
        history.append(dict(epoch=epoch,train=train_row,tune=tune_row,elapsed_s=time.perf_counter()-started))
        write(OUT/'learning_curve.json',history)
        torch.save(net.state_dict(),OUT/'last.pt')
        if epoch in (20,40,60,80):
            (OUT/'checkpoints').mkdir(parents=True,exist_ok=True)
            torch.save(net.state_dict(),OUT/'checkpoints'/f'epoch_{epoch:02d}.pt')
        if tune_row['loss']<best-1e-6:
            best=tune_row['loss'];best_epoch=epoch
            torch.save(net.state_dict(),OUT/'best.pt')
        if epoch-best_epoch>=cfg['patience_tune_evaluations']:
            break
    write(OUT/'train_summary.json',dict(parameters=parameters,epochs=len(history),
          best_epoch=best_epoch,best_tune_loss=best,seed=seed,train_rows=len(train[0]),
          tune_rows=len(tune[0]),elapsed_s=time.perf_counter()-started,
          last_group_usage=history[-1]['train']['group_usage'],
          best_checkpoint=str(OUT/'best.pt'),last_checkpoint=str(OUT/'last.pt'),
          heldout192_read=False,dev64_read=False))

if __name__=='__main__':main()
