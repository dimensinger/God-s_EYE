"""Compare actual nested 6/7/8 parameter models on identical observations.

No image identity, colors, scramble, future observations or outcome is used.
Existing physical and strict all-point checks remain mandatory.
"""
import time
import numpy as np
from scipy.optimize import least_squares

def select(query,prediction,*,sigma_roi):
 from model import q_project
 from refine_visible_trial import assignments_batch
 from refine_matching import MatchingContext
 from refine_exact import physical_guard
 start=time.perf_counter();points=query['points'];xy=np.asarray([p.get('xy',p.get('xy_roi')) for p in points],float);types=np.asarray([p['type']=='center' for p in points],int)
 K=np.asarray(query['H_full_to_roi'])@np.asarray(query['K']);ctx=MatchingContext(xy,types);N=2*len(xy);original=prediction['candidates'];fits=[]
 def status(q):return assignments_batch([q],[xy],[types],K,contexts=[ctx])[0]
 for active in [(),(6,),(7,),(6,7)]:
  free=np.array(list(range(6))+list(active));seeds={}
  for index,c in enumerate(original):
   q=np.array(c['q'],float)
   for k in (6,7):
    if k not in active:q[k]=0.
   a=status(q)
   if a['slots'] is None:continue
   key=tuple(a['slots']);old=seeds.get(key)
   if old is None or a['cost']<old[2]['cost']:seeds[key]=(q,index,a)
  for q,index,a in seeds.values():
   opt=None
   for _ in range(3):
    slots=np.asarray(a['slots']);template=q.copy()
    def residual(x):
     trial=template.copy();trial[free]=x
     return (q_project(trial,K)[slots]-xy).ravel()
    if N-len(free)<2:break
    opt=least_squares(residual,q[free],method='lm',max_nfev=100,ftol=1e-8,xtol=1e-8,gtol=1e-8)
    q[free]=opt.x;a=status(q)
    if a['slots'] is None or np.array_equal(slots,a['slots']):break
   if opt is None or a['slots'] is None:continue
   rank=int(np.linalg.matrix_rank(opt.jac));physical=bool(physical_guard(q))
   supported=all(np.any((a['slots']>=4*(k-6))&(a['slots']<4*(k-5))) for k in active)
   valid=bool(a['strict'] and physical and rank==len(free) and supported and opt.success)
   cost=float(a['cost']);bic=N*cost/(sigma_roi*sigma_roi)+len(free)*np.log(N)
   fits.append(dict(q=q.tolist(),active_layers=list(active),parameters=len(free),jacobian_rank=rank,bic=float(bic),cost=cost,max_error=float(a['maxerror']),strict=bool(a['strict']),physical=physical,valid=valid,seed_index=index))
 eligible=[f for f in fits if f['valid']]
 if not eligible:return prediction,dict(changed=False,reason='no_identifiable_strict_model',seconds=time.perf_counter()-start,models=fits)
 best=min(eligible,key=lambda f:(f['bic'],f['parameters'],f['cost']));c=dict(original[best['seed_index']]);c.update(q=best['q'],observation_cost=best['cost'],max_point_error_px=best['max_error'],strict_inliers_5px=True,strict_all_observed_5px=True,excluded_observation_index=None,retained_observation_indices=list(range(len(xy))),source='nested_geometry_refit',model_selection=best)
 out=dict(prediction);out['candidates']=[c]+original[:15]
 return out,dict(changed=True,selection='Known-noise BIC over fitted 6/7/8-parameter models; calibration residual with residual-DOF correction; common full effective observations; existing strict5 and physical guard',sigma_roi=sigma_roi,selected=best,seconds=time.perf_counter()-start,models=fits)
