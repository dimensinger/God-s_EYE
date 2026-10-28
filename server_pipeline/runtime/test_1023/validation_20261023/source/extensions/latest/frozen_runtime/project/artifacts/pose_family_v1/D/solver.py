"""Bounded source-oracle LM; fixed observed ROI, typed unknown correspondence.
State parameters: R matrix, theta1/theta2/alpha/beta radians, r millimetres.
Local tangent columns: left SO3(3), layers(2), ray(2), range(1).
No training, production mutation, or runtime guarantee.
"""
import sys,time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'A'))
import geometry_contract as g
import numpy as np
from scipy.spatial.transform import Rotation
from scipy.optimize import linear_sum_assignment
SCALES=np.array([.05]*7+[20.])

def skew(v):
 x,y,z=v;return np.array([[0,-z,y],[z,0,-x],[-y,x,0.]])

def state(raw):
 p=np.asarray(raw,float)
 return dict(R=g.D['rotation'](p[:3]),theta=np.radians(p[6:8]),ray=np.radians(p[4:6]),r=float(p[3]))

def update(s,d):
 return dict(R=Rotation.from_rotvec(d[:3]).as_matrix()@s['R'],theta=s['theta']+d[3:5],ray=s['ray']+d[5:7],r=s['r']+d[7])

def internal(s):
 a,b=s['ray'];v=np.array([np.tan(a),np.tan(b),1.]);n=v/np.linalg.norm(v)
 return np.r_[Rotation.from_matrix(s['R']).as_rotvec(),s['r']*n/(56/3),s['theta']]

def project(s,H,jac=True):
 q=internal(s); uv=np.empty((14,2))
 # Analytic direct local Jacobian, avoiding inverse rotvec chart near pi.
 a,b=s['ray'];v=np.array([np.tan(a),np.tan(b),1.]);nv=np.linalg.norm(v);n=v/nv
 dn=(np.eye(3)-np.outer(n,n))/nv@np.array([[1/np.cos(a)**2,0],[0,1/np.cos(b)**2],[0,0]])
 dt=np.c_[s['r']*dn,n]/(56/3); K=H@g.K
 out=np.zeros((14,2,8))
 for i in range(14):
  m=(g.C['CORNERS'][i] if i<8 else g.C['CENTERS'][i-8]).copy();dm=np.zeros((3,2))
  if i<8:
   layer=0 if i<4 else 1; sign=-1 if i<4 else 1;ang=sign*s['theta'][layer]
   c,t=np.cos(ang),np.sin(ang);m=np.array([c*m[0]-t*m[1],t*m[0]+c*m[1],m[2]])
   dm[:,layer]=sign*np.array([-m[1],m[0],0])
  rm=s['R']@m; X=rm+q[3:6];h=K@X
  uv[i]=h[:2]/h[2]
  jp=(K[:2]-uv[i,:,None]*K[2])/h[2]
  if jac:out[i]=jp@np.c_[-skew(rm),s['R']@dm,dt]
 return (uv,out) if jac else uv

def visibility(s):
 q=internal(s)
 return g.C['_state'](q,g.K,np.array([1920,1080.]),*[g.C[k] for k in ('COORDS','LOCAL','TRI','CORNERS','CENTERS','OWNERS')])[1]

def match(uv,mask,obs,types,eps=None):
 slots=np.full(len(obs),-1,int)
 for typ in [0,1]:
  oi=np.where(types==typ)[0]; ci=np.where(mask & (np.arange(14)>=8 if typ else np.arange(14)<8))[0]
  if len(oi)>len(ci):return None
  if not len(oi):continue
  cost=((obs[oi,None,:]-uv[None,ci,:])**2).sum(2)
  if eps is None:
   r,c=linear_sum_assignment(cost); slots[oi[r]]=ci[c]
  else:
   # Exact injective feasibility, not merely whether LS-optimal assignment passes.
   edges=[np.where(row<=eps*eps+1e-12)[0].tolist() for row in cost];owner={}
   def augment(i,seen):
    for j in edges[i]:
     if j in seen:continue
     seen.add(j)
     if j not in owner or augment(owner[j],seen):owner[j]=i;return True
    return False
   if not all(augment(i,set()) for i in sorted(range(len(oi)),key=lambda i:len(edges[i]))):return None
   for j,i in owner.items():slots[oi[i]]=ci[j]
 return slots

def in_box(R,lo=0,hi=90):
 # Euler xyz is RzRyRx. Test both nonsingular equivalent Euler branches.
 e=Rotation.from_matrix(R).as_euler('xyz',degrees=True)
 alt=np.array([e[0]+180,180-e[1],e[2]+180]);
 return any(np.all(((z+360)%360)>=lo-1e-8) and np.all(((z+360)%360)<=hi+1e-8) for z in (e,alt))

def solve(seed,obs,types,H,eps=5.,max_iter=8,max_reassign=2,rotation_mode='allow_exit',max_seconds=30.,r_bounds=(200.,800.),ray_bounds_deg=(30.,20.)):
 start=time.perf_counter();s=state(seed) if not isinstance(seed,dict) else seed
 obs=np.asarray(obs,float);types=np.asarray(types,int)
 if len(obs)==0:raise ValueError('No retained observations')
 if rotation_mode not in ('allow_exit','euler_0_90'):raise ValueError('Unknown rotation mode')
 counts=dict(projections=0,visibility=0,jacobians=0,linear_solves=0,matches=0,reassignments=0,rejections=0,network_calls=0)
 history=[];lam=.1
 mask=visibility(s);counts['visibility']+=1
 uv=project(s,H,False);counts['projections']+=1
 slots=match(uv,mask,obs,types);counts['matches']+=1
 if slots is None:return dict(valid=False,reason='insufficient_typed_visible_points',counts=counts)
 for it in range(max_iter):
  if time.perf_counter()-start>max_seconds:break
  uv,J=project(s,H);counts['projections']+=1;counts['jacobians']+=1
  residual=(uv[slots]-obs).reshape(-1);Jn=J[slots].reshape(-1,8)*SCALES
  if np.max(np.linalg.norm(residual.reshape(-1,2),axis=1))<1e-5:break
  z=np.linalg.solve(Jn.T@Jn+lam*np.eye(8),-Jn.T@residual);counts['linear_solves']+=1
  z*=min(1.,1/max(np.linalg.norm(z),1e-15));trial=update(s,SCALES*z)
  trial['theta']=np.clip(trial['theta'],0,np.pi/2) # projected trial, requires real residual improvement
  if trial['r']<r_bounds[0] or trial['r']>r_bounds[1] or np.any(abs(trial['ray'])>np.radians(ray_bounds_deg)) or np.any(trial['theta']<0) or np.any(trial['theta']>np.pi/2) or (rotation_mode=='euler_0_90' and not in_box(trial['R'])):
   lam*=10;counts['rejections']+=1;history.append(dict(iteration=it,accepted=False,reason='domain_guard'));continue
  uv2=project(trial,H,False);counts['projections']+=1;m2=visibility(trial);counts['visibility']+=1
  sl2=slots.copy();changed=not np.array_equal(mask,m2)
  if changed or counts['reassignments']<max_reassign:
   if counts['reassignments']>=max_reassign:
    lam*=10;counts['rejections']+=1;history.append(dict(iteration=it,accepted=False,reason='visibility_guard'));continue
   proposal=match(uv2,m2,obs,types);counts['matches']+=1
   if proposal is None:
    lam*=10;counts['rejections']+=1;continue
   if changed or not np.array_equal(proposal,slots):counts['reassignments']+=1
   sl2=proposal
  loss2=float(np.sum((uv2[sl2]-obs)**2));accepted=loss2<float(residual@residual)
  history.append(dict(iteration=it,accepted=accepted,loss_before=float(residual@residual),loss_after=loss2,visibility_changed=changed))
  if accepted:s=trial;slots=sl2;mask=m2;lam=max(lam/3,1e-8)
  else:lam*=10;counts['rejections']+=1
 uv,J=project(s,H);counts['projections']+=1;counts['jacobians']+=1
 final=match(uv,mask,obs,types,eps);counts['matches']+=1
 if final is not None:slots=final
 res=(uv[slots]-obs).reshape(-1)
 return dict(valid=final is not None,reason='feasible' if final is not None else 'budget_or_local_failure',state=s,matches=slots,residual=res,Jacobian_2m_by_8=J[slots].reshape(-1,8),parameter_scales=SCALES,visibility_signature=mask,counts=counts,history=history,max_error_px=float(np.max(np.linalg.norm(res.reshape(-1,2),axis=1))),elapsed_seconds=time.perf_counter()-start,rotation_mode=rotation_mode,roi_mode='fixed_observed_H',local_chart='left_SO3_layers_ray_r')

def lift_from_roi(seed,H,roi_margin=1.5,rounds=3):
 """Approximate physical initialization, no GT; assumes ROI centered on true bbox.
 Uses observed ROI H and stated 1.5 bbox rule, NOT visible-point bbox (missing points).
 No claim exact with detector errors or arbitrary ROI padding. R/layers unchanged.
 """
 s=state(seed) if not isinstance(seed,dict) else seed
 center=g.apply_H(np.array([[160.,160.]]),np.linalg.inv(H))[0]
 gain=float(np.sqrt(abs(np.linalg.det(H[:2,:2])))); desired=320/(gain*roi_margin)
 for _ in range(rounds):
  q=internal(s); rr=Rotation.from_matrix(s['R']).as_euler('xyz',degrees=True)
  geom=g.D['project'](dict(R_deg=rr,r_mm=s['r'],ray_deg=np.degrees(s['ray']),theta_deg=np.degrees(s['theta'])),g.K,(1920,1080))
  box=np.array(geom['bbox_xyxy']);mid=(box[:2]+box[2:])/2;side=max(box[2:]-box[:2]);t=q[3:6]*(56/3)
  ratio=side/desired;t*=ratio
  t[0]+=(center[0]-mid[0])*t[2]/g.K[0,0];t[1]+=(center[1]-mid[1])*t[2]/g.K[1,1]
  s=dict(R=s['R'].copy(),theta=s['theta'].copy(),ray=np.arctan(t[:2]/t[2]),r=float(np.linalg.norm(t)))
 return s,dict(method='three_bbox_size_center_physical_translation_steps',rounds=rounds,projection_bbox_calls=rounds,assumptions='known centered square ROI with declared bbox margin; common camera axes and K',seed_lift_validated=False)
