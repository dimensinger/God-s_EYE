"""One learned suggestion with parent retention; short physical LM comparison.
The returned pool is diagnostic and can contain non-strict states.
Only pipeline.py filters and exposes deployable strict candidates.
No GT inputs or online translation/scale grid.
"""
import sys,json,time
from pathlib import Path
import numpy as np,torch
from scipy.spatial.transform import Rotation
from scipy.optimize import linear_sum_assignment
from model import *
sys.path.insert(0,str(ROOT/'artifacts/pose_family_v1/D'))
import solver
SCALE=np.array([.1,.1,.1,1.5,1.5,1.5,.1,.1])

def project_jac(q,Kroi):
    R=fast_rotation(q[:3]);pts=BASE.copy();der=np.zeros((14,3,2))
    for lo,hi,ang,layer,sign in [(0,4,-q[6],0,-1),(4,8,q[7],1,1)]:
        c,s=np.cos(ang),np.sin(ang);x,y=pts[lo:hi,:2].T.copy();pts[lo:hi,0]=c*x-s*y;pts[lo:hi,1]=s*x+c*y
        der[lo:hi,:,layer]=sign*np.column_stack([-pts[lo:hi,1],pts[lo:hi,0],np.zeros(4)])
    rm=pts@R.T;camera=rm+q[3:6];h=camera@Kroi.T;uv=h[:,:2]/h[:,2:];jp=(Kroi[None,:2,:]-uv[:,:,None]*Kroi[None,2:3,:])/h[:,2:,None]
    x,y,z=rm.T;zero=np.zeros(14);skew=np.stack([zero,-z,y,z,zero,-x,-y,x,zero],1).reshape(14,3,3)
    jr=np.concatenate([-skew,np.broadcast_to(np.eye(3),(14,3,3)),np.einsum('ab,pbc->pac',R,der)],axis=2)
    return uv,jp@jr

from fast_guard import guard_q_compiled as guard_q
def physical_guard(q):
    return guard_q(q,geom.K)

def assignment(q,xy,types,Kroi,perform_strict=True):
    uv=q_project(q,Kroi);vm=q_visible(q,geom.K);slots=solver.match(uv,vm,xy,types)
    if slots is None:return dict(cost=float('inf'),uv=uv,visible=vm,slots=None,strict=False)
    residual=uv[slots]-xy;feasible_slots=solver.match(uv,vm,xy,types,eps=5) if perform_strict else None;strict=(feasible_slots is not None) if perform_strict else None
    reported_residual=(uv[feasible_slots]-xy) if feasible_slots is not None else residual
    return dict(cost=float((residual*residual).mean()),uv=uv,visible=vm,slots=slots,strict=strict,maxerror=float(np.linalg.norm(reported_residual,axis=1).max()))

def short_lm(q,xy,types,Kroi,steps=4,initial=None):
    q=q.copy();a=assignment(q,xy,types,Kroi) if initial is None else initial;lam=.03;history=[]
    for _ in range(steps):
        if a['slots'] is None:break
        uv,J=project_jac(q,Kroi);r=(uv[a['slots']]-xy).reshape(-1);jj=J[a['slots']].reshape(-1,8)*SCALE
        # Bounded step, matching objective shared with suggestion acceptance.
        d=np.linalg.solve(jj.T@jj+lam*np.diag(np.maximum(np.diag(jj.T@jj),1)),-jj.T@r);d*=min(1.,1./max(np.linalg.norm(d),1e-12));d*=SCALE
        p=q.copy();p[:3]=(Rotation.from_rotvec(d[:3])*Rotation.from_rotvec(q[:3])).as_rotvec();p[3:6]+=d[3:6];p[6:]=np.clip(p[6:]+d[6:],0,np.pi/2)
        if physical_guard(p):
            b=assignment(p,xy,types,Kroi,perform_strict=False)
            if b['cost']<a['cost']:q=p;a=b;lam=max(lam/3,1e-6);history.append(True);continue
        lam*=5;history.append(False)
    if a['strict'] is None:
        feasible_slots=solver.match(a['uv'],a['visible'],xy,types,eps=5);a['strict']=feasible_slots is not None
        if feasible_slots is not None:a['maxerror']=float(np.linalg.norm(a['uv'][feasible_slots]-xy,axis=1).max())
    return q,a,history

def suggest_frame(model,qarray,xy,types,confidence,Kroi,with_lm=False,lm_steps=4):
    if not len(qarray):return [],dict(calls=0,accepted=0,seeds=0)
    start=time.perf_counter();features=[];before=[]
    for q in qarray:
        a=assignment(q,xy,types,Kroi);before.append(a);features.append(encode(q,xy,types,confidence,a['uv'],a['visible'],Kroi))
    tensors=[torch.from_numpy(np.stack([f[j] for f in features])) for j in range(5)]
    if model.context_features==19:
        rr=Rotation.from_rotvec(np.asarray(qarray)[:,:3]).as_matrix()[:,:,:2].reshape(-1,6).astype(np.float32);tensors[-1]=torch.cat([tensors[-1],torch.from_numpy(rr)],1)
    with torch.no_grad():raw=model(*tensors).numpy()
    suggested=[];accepted=0;pool=[]
    for idx,(q,d,a) in enumerate(zip(qarray,raw,before)):
        candidate=apply_update(q,d,Kroi);new=a;chosen=q
        if physical_guard(candidate):
            trial=assignment(candidate,xy,types,Kroi,perform_strict=not with_lm)
            if trial['cost']<a['cost']:chosen=candidate;new=trial;accepted+=1
        if with_lm:chosen,new,_=short_lm(chosen,xy,types,Kroi,steps=lm_steps,initial=new)
        for state,status,source in [(q,a,'parent'),(chosen,new,'corrected')]:
            if physical_guard(state) and np.isfinite(status['cost']):pool.append(dict(q=state.tolist(),cost=status['cost'],strict=status['strict'],maxerror=status.get('maxerror'),parent=idx,source=source))
        suggested.append(chosen)
    pool.sort(key=lambda p:(p['cost'],p['parent'],p['source']));result=[];seen=set()
    for p in pool:
        key=tuple(np.round(p['q'],9))
        if key not in seen:result.append(p);seen.add(key)
        if len(result)==16:break
    return result,dict(calls=1,accepted=accepted,seeds=len(qarray),elapsed_ms=(time.perf_counter()-start)*1000)
