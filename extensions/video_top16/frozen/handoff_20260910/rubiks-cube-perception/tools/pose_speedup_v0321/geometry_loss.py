"""Differentiable conditional geometry; truth is used only inside training loss."""
import numpy as np
import torch
from tools.pose_mixed_joint.geometry_adapter import geometry,axial_symmetries

def dynamic_points(raw):
    # Extremely short vectors carry no reliable direction; use zero angle and no angle gradient.
    length=raw.square().sum(-1).sqrt()
    fallback=torch.zeros_like(raw);fallback[...,1]=1
    safe=torch.where((length>=1e-4)[...,None],raw,fallback)
    angles=torch.atan2(safe[...,0],safe[...,1])/4
    base=torch.as_tensor(np.vstack((geometry().get_dynamic_corners('z',0.,0.),geometry().CENTERS_3D)),dtype=raw.dtype,device=raw.device)
    z=base[:,2]
    turn=torch.where(z[None,None,:]>0,-angles[:,:,0,None],angles[:,:,1,None])
    turn=torch.where((torch.arange(14,device=raw.device)<8)[None,None,:],turn,torch.zeros_like(turn))
    c,s=torch.cos(turn),torch.sin(turn)
    x=c*base[None,None,:,0]-s*base[None,None,:,1]
    y=s*base[None,None,:,0]+c*base[None,None,:,1]
    return torch.stack((x,y,base[None,None,:,2].expand_as(x)),-1),length

def geometry_table(raw,batch,meta,R_condition=None,t_condition=None,condition_valid=None):
    X,Y,M,A,UV=batch
    points,length=dynamic_points(raw)
    R=meta['R'] if R_condition is None else R_condition
    t=meta['t'] if t_condition is None else t_condition
    symmetry=torch.as_tensor(np.asarray(axial_symmetries()),dtype=raw.dtype,device=raw.device)
    transformed=torch.einsum('bij,skj->bsik',R,symmetry)
    camera=torch.einsum('bsij,bgkj->bgski',transformed,points)+t[:,None,None,None,:]
    depth=camera[...,2]
    usable_depth=depth>1e-5
    projected=torch.einsum('bij,bgskj->bgski',meta['K'],camera)
    projected=projected[...,:2]/projected[...,2,None].clamp(min=1e-5)
    gather=Y.clamp(min=0,max=13)[:,None,:,:,None].expand(-1,4,-1,-1,2)
    predicted=projected.gather(3,gather)
    target=UV.gather(2,Y.clamp(min=0,max=13)[...,None].expand(-1,-1,-1,2))
    target=target*meta['size'][:,None,None,:]+meta['origin'][:,None,None,:]
    distance=((predicted-target[:,None]).square().sum(-1)+1e-12).sqrt()/3.
    robust=torch.where(distance<=1,.5*distance.square(),distance-.5)
    valid=(Y>=0)&(Y<14)&M[:,None,:]
    good=usable_depth.gather(3,Y.clamp(min=0,max=13)[:,None].expand(-1,4,-1,-1))
    group_valid=(good|~valid[:,None]).all(-1)
    if condition_valid is not None:group_valid=group_valid&condition_valid[:,None,None]
    table=(robust*valid[:,None]).sum(-1)/valid.sum(-1).clamp(min=1)[:,None]
    table=torch.where(group_valid,table,torch.zeros_like(table))
    return table,dict(valid_conditions=group_valid,short_vectors=length<1e-4)
