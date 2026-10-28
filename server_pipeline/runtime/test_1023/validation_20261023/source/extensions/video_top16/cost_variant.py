"""Cost-only experiment. Patches are scoped to a single serial inference call.

Frozen source files, library, candidate counts and optimization budgets are untouched.
"""
from contextlib import contextmanager, ExitStack
from unittest.mock import patch
from dataclasses import replace
import numpy as np
from scipy.optimize import linear_sum_assignment

LAMBDA = 12.0
DEADZONE = 3.0

def rho(d):
    z = np.maximum(np.asarray(d)/3.0-1.0, 0.)
    return np.where(z <= 1., .5*z*z, z-.5)

def cost_matrix(uv, mask, data):
    n=len(data['xy'])
    distance=np.linalg.norm(data['xy'][:,None]-uv[None],axis=-1)
    good=(data['kind'][:,None] == (np.arange(14)>=8)[None]) & mask[None] & (distance<=40.)
    cost=np.full((n,14+n),1e6)
    cost[:,:14]=np.where(good,rho(distance)*data['weight'][:,None],1e6)
    cost[np.arange(n),14+np.arange(n)]=LAMBDA
    return cost

def matrix_assignment(uv,mask,data):
    cost=cost_matrix(uv,mask,data);r,c=linear_sum_assignment(cost)
    slots=np.full(len(cost),-1,int);slots[r[c<14]]=c[c<14]
    return float(cost[r,c].sum()/max(len(cost),1)),slots,int((slots>=0).sum())

def assign(q,data):
    from tools.pose_speedup_v041.geometry import project,visible
    return matrix_assignment(project(q,data['K'])[0],visible(q,data['K'],data['image']),data)

def cache_assign(self,q,phase,cfg):
    if phase!='strict':raise ValueError('This experiment only enables strict M4 refinement')
    return matrix_assignment(*self.get(q),self.data)

def lower_bounds_batch(uv,visibility,data):
    total=np.zeros(len(uv))
    for p,k,w in zip(data['xy'],data['kind'],data['weight']):
        a,b=(0,8) if k==0 else (8,14)
        d=np.linalg.norm(uv[:,a:b]-p,axis=-1)
        nearest=np.min(np.where(visibility[:,a:b],d,np.inf),axis=1)
        total+=np.where(nearest<=40.,np.minimum(rho(nearest)*w,LAMBDA),LAMBDA)
    v=total/len(data['xy'])
    return v-1e-7*np.maximum(1.,np.abs(v))

def unmatched(weight):
    out=np.zeros((len(weight),2));out[:,0]=np.sqrt(2*LAMBDA);return out

def changed_jacobian(original):
    def evaluate(q,K,xy,weight,slots,delta,unmatched_values,sigma,visible_mask=None):
        if sigma!=3.:raise ValueError('Strict M4 only')
        residual,jac=original(q,K,xy,weight,slots,delta,unmatched_values,sigma,visible_mask)
        r=residual.reshape(-1,2);j=jac.reshape(len(slots),2,-1)
        ids=np.flatnonzero(np.asarray(slots)>=0)
        if visible_mask is not None:ids=ids[np.asarray(visible_mask)[np.asarray(slots)[ids]]]
        if len(ids):
            old=r[ids].copy();norm=np.linalg.norm(old,axis=1);sw=np.sqrt(np.asarray(weight)[ids])
            t=norm/sw
            z=np.where(t<=1.,t,(t*t+1.)/2.)
            s=np.maximum(z-1.,0.)
            h=np.where(s<=1.,s,np.sqrt(np.maximum(2*s-1.,0.)))
            newnorm=sw*h
            f=np.divide(newnorm,norm,out=np.zeros_like(norm),where=norm>1e-15)
            dh=np.where(s<=1.,1.,1./np.maximum(h,1e-15))
            derivative=np.where(z>1.,dh*np.where(t<=1.,1.,t),0.)
            u=np.divide(old,norm[:,None],out=np.zeros_like(old),where=norm[:,None]>1e-15)
            proj=np.einsum('ni,nip->np',u,j[ids])
            j[ids]=f[:,None,None]*j[ids]+(derivative-f)[:,None,None]*u[:,:,None]*proj[:,None,:]
            r[ids]=f[:,None]*old
        return r.ravel(),j.reshape(len(residual),-1)
    return evaluate

@contextmanager
def changed_cost():
    from tools.pose_speedup_v041 import refine
    from modules.v054 import lazy_assignment
    from modules.v056 import geometry_cache
    from pose_v06 import batch_pose_066
    with ExitStack() as stack:
        for mod,name,value in [(refine,'rho',rho),(refine,'assign',assign),
                (lazy_assignment,'rho',rho),(lazy_assignment,'reference_cost_matrix',cost_matrix),
                (lazy_assignment,'lower_bounds_batch',lower_bounds_batch),
                (geometry_cache.ExactPoseCache,'assign',cache_assign),
                (batch_pose_066,'assign',assign),(batch_pose_066,'vector_unmatched',unmatched)]:
            stack.enter_context(patch.object(mod,name,value))
        yield

def index_exact(self,ids,points,kind,fx):
    ids=np.asarray(ids,int);out=np.zeros(len(ids))
    for start in range(0,len(ids),8192):
        selected=ids[start:start+8192];loss=np.zeros(len(selected))
        for p,k in zip(points,kind):
            a,b=(0,8) if k==0 else (8,14)
            d=np.linalg.norm(self.xy[selected,a:b]-p,axis=-1)
            nearest=np.min(np.where(self.mask[selected,a:b],d,np.inf),axis=1)*fx
            # Same 20px rough matching radius as the packaged baseline.
            # Missing-point cost is discontinuous at this existing cutoff.
            loss+=np.where(nearest<20.,rho(nearest),LAMBDA)
        out[start:start+8192]=loss
    return out
