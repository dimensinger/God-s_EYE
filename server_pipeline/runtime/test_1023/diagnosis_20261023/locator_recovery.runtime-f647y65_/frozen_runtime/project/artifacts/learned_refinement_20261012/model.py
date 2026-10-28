"""Eight-DOF candidate-conditioned physical correction; no independent 2D warp.
Projection-scale output is log-depth ratio at model origin, not exact object scale.
"""
from pathlib import Path
import sys
import numpy as np
import torch
from torch import nn
from scipy.spatial.transform import Rotation
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'artifacts/pose_family_v1/A'))
import geometry_contract as geom
BASE=np.vstack([geom.C['CORNERS'],geom.C['CENTERS']])
KIND=np.r_[np.zeros(8),np.ones(6)]
from fast_geometry_kernel import _state as fast_state, _rotation as fast_rotation
LIMIT=np.array([np.deg2rad(40)]*3+[.2,.2,.4]+[np.deg2rad(40)]*2)

def q_project(q,K,H=None):
    q=np.asarray(q); R=fast_rotation(q[:3]); pts=BASE.copy()
    for lo,hi,ang in [(0,4,-q[6]),(4,8,q[7])]:
        c,s=np.cos(ang),np.sin(ang); x,y=pts[lo:hi,:2].T.copy();pts[lo:hi,0]=c*x-s*y;pts[lo:hi,1]=s*x+c*y
    camera=pts@R.T+q[3:6];h=camera@(K if H is None else H@K).T
    return h[:,:2]/h[:,2:]

def q_visible(q,K):
    return fast_state(q,np.asarray(K,dtype=float),np.array([1920,1080.]),*[geom.C[k] for k in ('COORDS','LOCAL','TRI','CORNERS','CENTERS','OWNERS')])[1]

def apply_update(q,raw,Kroi):
    q=np.asarray(q);d=np.asarray(raw)*LIMIT;out=q.copy()
    out[:3]=(Rotation.from_rotvec(d[:3])*Rotation.from_rotvec(q[:3])).as_rotvec()
    center=Kroi@q[3:6];center=center[:2]/center[2]; center+=320*d[3:5]
    ray=np.linalg.solve(Kroi,np.r_[center,1.]);out[3:6]=ray/ray[2]*(q[5]*np.exp(-d[5]));out[6:]=q[6:]+d[6:]
    return out

def inverse_update(src,target,Kroi):
    a=Kroi@src[3:6];b=Kroi@target[3:6]
    return np.r_[(Rotation.from_rotvec(target[:3])*Rotation.from_rotvec(src[:3]).inv()).as_rotvec(),(b[:2]/b[2]-a[:2]/a[2])/320,np.log(src[5]/target[5]),target[6:]-src[6:]]/LIMIT

def encode(q,xy,kind,confidence,uv,visible,Kroi):
    """Baseline-compatible fields at fixed isotropic320 ROI; vectorized nearest typed point.
    Context changes only unit conversion: t is in current 56/3 mm cubies.
    """
    n=len(xy);obs=np.zeros((64,8),np.float32);om=np.arange(64)<n
    x=(np.asarray(xy)-160)/320;u=(np.asarray(uv)-160)/320
    dif=x[:,None,:]-u[None,:,:];dist=(dif*dif).sum(-1)
    ok=visible[None,:]&(np.asarray(kind)[:,None]==KIND[None,:]);dist=np.where(ok,dist,np.inf)
    ix=dist.argmin(1);valid=ok.any(1);delta=np.where(valid[:,None],dif[np.arange(n),ix],0)
    nearest=np.where(valid,np.minimum(np.sqrt(dist[np.arange(n),ix]),1),1)
    obs[:n]=np.column_stack((x,kind,np.clip(confidence,.05,1),np.clip(delta,-1,1),nearest,valid))
    projected=np.column_stack((u,KIND,visible,np.ones(14))).astype(np.float32)
    context=np.array([Kroi[0,0]/320,Kroi[1,1]/320,1,1,n/64,np.mean(np.asarray(kind)==0) if n else 0,np.mean(np.asarray(kind)==1) if n else 0,np.mean(visible),np.linalg.norm(q[3:6])/60,np.sin(q[6]),np.cos(q[6]),np.sin(q[7]),np.cos(q[7])],np.float32)
    return obs,om,projected,np.asarray(visible,bool),context

class Correction(nn.Module):
    def __init__(self,width=32,hidden=64,context_features=13):
        super().__init__();self.width=width;self.hidden=hidden;self.context_features=context_features
        self.observed=nn.Sequential(nn.Linear(8,width),nn.SiLU(),nn.Linear(width,width),nn.SiLU())
        self.projected=nn.Sequential(nn.Linear(5,width),nn.SiLU(),nn.Linear(width,width),nn.SiLU())
        self.head=nn.Sequential(nn.Linear(4*width+context_features,hidden),nn.SiLU(),nn.Linear(hidden,hidden),nn.SiLU(),nn.Linear(hidden,8),nn.Tanh())
    @staticmethod
    def pool(x,m):
        a=m.unsqueeze(-1);mean=(x*a).sum(1)/a.sum(1).clamp(min=1);mx=x.masked_fill(~a,torch.finfo(x.dtype).min).max(1).values
        mx=torch.where(m.any(1,keepdim=True),mx,torch.zeros_like(mx));return torch.cat([mean,mx],-1)
    def forward(self,obs,om,proj,pm,ctx):
        return self.head(torch.cat([self.pool(self.observed(obs),om),self.pool(self.projected(proj),pm),ctx],-1))

def rotation_torch(v):
    # sinc implementation stays differentiable at exactly zero.
    theta=torch.linalg.vector_norm(v,dim=-1);x,y,z=v.unbind(-1);zero=torch.zeros_like(x)
    skew=torch.stack([zero,-z,y,z,zero,-x,-y,x,zero],-1).reshape(-1,3,3)
    eye=torch.eye(3,device=v.device,dtype=v.dtype).expand(v.shape[0],3,3)
    a=torch.sinc(theta/torch.pi);b=.5*torch.sinc(theta/(2*torch.pi))**2
    return eye+a[:,None,None]*skew+b[:,None,None]*(skew@skew)

def projection_after(raw,R,t,layers,Kroi):
    d=raw*torch.as_tensor(LIMIT,dtype=raw.dtype,device=raw.device)
    newR=rotation_torch(d[:,:3])@R
    z=t[:,2]*torch.exp(-d[:,5]);newt=torch.stack([z*(t[:,0]/t[:,2]+320*d[:,3]/Kroi[:,0,0]),z*(t[:,1]/t[:,2]+320*d[:,4]/Kroi[:,1,1]),z],-1)
    newlayer=layers+d[:,6:]
    pts=torch.as_tensor(BASE,dtype=raw.dtype,device=raw.device).unsqueeze(0).expand(len(raw),-1,-1)
    ang=torch.cat([-newlayer[:,0,None].expand(-1,4),newlayer[:,1,None].expand(-1,4),torch.zeros((len(raw),6),device=raw.device)],1)
    c,s=torch.cos(ang),torch.sin(ang);xx=c*pts[:,:,0]-s*pts[:,:,1];yy=s*pts[:,:,0]+c*pts[:,:,1]
    p=torch.stack([xx,yy,pts[:,:,2]],-1)@newR.transpose(1,2)+newt[:,None,:];hp=p@Kroi.transpose(1,2)
    return hp[:,:,:2]/hp[:,:,2:],newR,newt,newlayer
