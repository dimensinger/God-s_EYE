"""Observation-only ROI-normalized capture stage; final scoring stays strict."""
import numpy as np
from scipy.optimize import linear_sum_assignment,least_squares
from .geometry import project,visible
from .refine import candidate,in_distance_domain
from tools.pose_speedup_v01.surface_guard import SurfaceGuard

def scale(data):return max(float(np.max(data['roi'][2:]-data['roi'][:2])),1.)
def rho(d,sigma):
    r=np.asarray(d)/sigma
    return np.where(r<=1,.5*r*r,r-.5)

def wide_assign(q,data,settings):
    uv,_=project(q,data['K']);mask=visible(q,data['K'],data['image'])
    distance=np.linalg.norm(data['xy'][:,None]-uv[None],axis=-1)/scale(data)
    n=len(data['xy']);compatible=data['kind'][:,None]==(np.arange(14)>=8)[None,:]
    good=compatible&mask[None,:]&(distance<=settings['radius_roi'])
    cost=np.full((n,14+n),1e6)
    cost[:,:14]=np.where(good,rho(distance,settings['sigma_roi'])*data['weight'][:,None],1e6)
    cost[np.arange(n),14+np.arange(n)]=rho(settings['unmatched_roi'],settings['sigma_roi'])*data['weight']
    rr,cc=linear_sum_assignment(cost);slots=np.full(n,-1,int);slots[rr[cc<14]]=cc[cc<14]
    return float(cost[rr,cc].sum()/max(n,1)),slots,int(np.sum(slots>=0))

def prepare(q,data,cfg):
    settings=cfg['coarse'];q=np.array(q,float,copy=True);guard=SurfaceGuard();calls=steps=0
    initial,slots,initial_support=wide_assign(q,data,settings)
    for outer in range(settings['outer']):
        score,slots,support=wide_assign(q,data,settings)
        if not support:break
        origin=q.copy();delta=np.r_[[np.radians(20.)]*3,[max(np.linalg.norm(q[3:6]),3.)*.15]*3]
        unmatched=np.zeros((len(data['xy']),2))
        unmatched[:,0]=np.sqrt(2*rho(settings['unmatched_roi'],settings['sigma_roi'])*data['weight'])
        def residual(step):
            nonlocal calls
            calls+=1;state=origin.copy();state[:6]+=step*delta
            if not in_distance_domain(state,cfg) or not guard.valid(candidate(state),'coarse'):return unmatched.ravel()
            uv,_=project(state,data['K']);mask=visible(state,data['K'],data['image'])
            out=unmatched.copy();ids=np.flatnonzero(slots>=0);ids=ids[mask[slots[ids]]]
            z=(uv[slots[ids]]-data['xy'][ids])/(scale(data)*settings['sigma_roi'])
            r=np.linalg.norm(z,axis=1);factor=np.ones_like(r);large=r>1
            factor[large]=np.sqrt(2*r[large]-1)/r[large]
            out[ids]=z*factor[:,None]*np.sqrt(data['weight'][ids,None])
            return out.ravel()
        fit=least_squares(residual,np.zeros(6),bounds=(-np.ones(6),np.ones(6)),
                          max_nfev=settings['max_nfev'],ftol=1e-5,xtol=1e-5,gtol=1e-5)
        steps+=fit.nfev;trial=origin.copy();trial[:6]+=fit.x*delta
        if in_distance_domain(trial,cfg) and guard.valid(candidate(trial),'coarse_accept'):
            new,_,_=wide_assign(trial,data,settings)
            if new<score-1e-10:q=trial
        if np.linalg.norm(q-origin)<1e-10:break
    final,_,support=wide_assign(q,data,settings)
    return q,dict(initial_cost=initial,final_cost=final,initial_support=initial_support,
        final_support=support,residual_calls=calls,optimizer_steps=steps,scale_px=scale(data))
