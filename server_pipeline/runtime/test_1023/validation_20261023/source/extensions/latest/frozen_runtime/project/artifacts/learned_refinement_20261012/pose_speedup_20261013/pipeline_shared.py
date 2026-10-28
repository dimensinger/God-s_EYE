"""Shared proposal primitives, independently comparable to the original pipeline.

No original module is modified or monkeypatched. SharedProposalMixin can also
be composed with the batched adapter once that adapter is accepted separately.
All public statistics/provenance remain original; private operation counts are
available as last_shared_counts after infer.
"""
import sys
from pathlib import Path
import numpy as np
from scipy.optimize import linear_sum_assignment
HERE=Path(__file__).resolve().parent
sys.path[:0]=[str(HERE),str(HERE.parent/'single_outlier_rescue_20261013'),
             str(HERE.parent/'alignment_rescue_20261013'),str(HERE.parent)]
from pipeline_outlier import SingleOutlierPipeline as OriginalPipeline
from pipeline_linear import SingleOutlierPipeline as LinearPipeline
from rescue import lift_q_fast_batch
from shared_proposals import SharedAlignmentRescue


class SharedProposalMixin:
 def __init__(self,*args,**kwargs):
  super().__init__(*args,**kwargs)
  self.compact.rescue=SharedAlignmentRescue.from_existing(self.compact.rescue)
  self.last_shared_counts={}
  self.last_shared_trace=None
 def infer(self,query):
  self.compact.rescue.begin_frame()
  try:return super().infer(query)
  finally:
   self.last_shared_counts=self.compact.rescue.end_frame()
   self.last_shared_trace=self.compact.rescue.last_shared_trace
 def outlier_seeds(self,obs,types,H,limit):
  """Single shared index query; at most32 triangles,4 neighbors,32 shared fits."""
  r=self.compact.rescue;n=len(obs);frame=r.frame_for(obs,types);d,code,anchor,L,quality=frame.descriptors()
  ranked=np.argsort(-quality,kind='stable');ranked=ranked[L[ranked]>=40]
  # Union of the best triangles after each possible single exclusion. Bounded32.
  by_exclude=[ranked[~np.any(anchor[ranked]==e,axis=1)] for e in range(n)]
  selected=[];seen=set()
  for depth in range(len(ranked)):
   for order in by_exclude:
    if depth<len(order) and int(order[depth]) not in seen:
     selected.append(int(order[depth]));seen.add(int(order[depth]))
     if len(selected)>=32:break
   if len(selected)>=32:break
  selected=np.array(selected,dtype=int)
  entries,triangles,distances=frame.query(selected,4)
  stats=dict(query_triangles=len(selected),neighbor_entries=len(entries),shared_fits=0,selected=0)
  if not len(entries):return [],stats
  members=r.data['members'][entries]
  ss,tt,error,ptypes=frame.anchor_residuals(entries,triangles)
  shift=tt+(ss[:,None]-1)*160;good=(ss>=.4)&(ss<=1.3)&(np.abs(shift).max(1)<=50)
  hypotheses=[]
  for i in np.flatnonzero(good):
   # Up to two worst residuals are hypotheses, never GT identities.
   for e in np.argsort(-error[i],kind='stable')[:2]:
    keep=np.arange(n)!=e
    if any(np.sum(types[keep]==k)>np.sum(ptypes[i]==k) for k in (0,1)):continue
    score=float(error[i,keep].mean())
    if np.isfinite(score):hypotheses.append((score,int(members[i]),int(e),float(ss[i]),tt[i].copy()))
  hypotheses.sort(key=lambda h:(h[0],h[1],h[2]));unique=[];seen=set()
  for h in hypotheses:
   key=(h[1],h[2])
   if key not in seen:unique.append(h);seen.add(key)
  # Reserve representation for plausible different exclusions, then fill by score.
  fitlist=[];chosen=set()
  for e in range(n):
   match=next((j for j,h in enumerate(unique) if h[2]==e),None)
   if match is not None and len(fitlist)<32:fitlist.append(unique[match]);chosen.add(match)
  for j,h in enumerate(unique):
   if len(fitlist)>=32:break
   if j not in chosen:fitlist.append(h)
  stats['shared_fits']=len(fitlist);fitted=[]
  for _,m,e,s,t in fitlist:
   keep=np.flatnonzero(np.arange(n)!=e);xy,ty=r.base.member_points(m);yy=obs[keep];kk=types[keep];slots=np.full(len(yy),-1);valid=True
   for _ in range(3):
    for kind in (0,1):
     rr=np.flatnonzero(kk==kind);cc=np.flatnonzero(ty==kind)
     if len(rr)>len(cc):valid=False;break
     if len(rr):
      cost=((yy[rr,None]-(s*xy[cc]+t)[None])**2).sum(2);a,b=linear_sum_assignment(cost);slots[rr[a]]=cc[b]
    if not valid:break
    x=xy[slots];xm=x.mean(0);ym=yy.mean(0);xx=x-xm;s=float(np.sum(xx*(yy-ym))/max(np.sum(xx*xx),1e-12));t=ym-s*xm
   if not valid:continue
   residual=np.linalg.norm(s*xy[slots]+t-yy,axis=1)
   if not .4<=s<=1.3 or np.abs(t+(s-1)*160).max()>50 or residual.max()>20:continue
   fitted.append((float(np.mean(residual**2)),m,e,s,t,float(residual.max()),slots,keep))
  fitted.sort(key=lambda x:(x[0],x[1],x[2]));seeds=[]
  for score,m,e,s,t,err,slots,keep in fitted:
   T=np.array([[s,0,t[0]],[0,s,t[1]],[0,0,1.]])
   try:q,_=lift_q_fast_batch([r.base.parameters[m]],np.linalg.inv(T)@H)
   except (ValueError,np.linalg.LinAlgError):continue
   if not np.isfinite(q).all():continue
   seeds.append(dict(q=q[0].tolist(),family_id=int(r.base.member_family[m]),member_row=m,excluded_observation_index=e,retained_observation_indices=keep.tolist(),similarity_scale=s,similarity_translation=t.tolist(),coherent_fit_mse=score,coherent_fit_max=err,coherent_assignment=slots.tolist()))
   if len(seeds)>=limit:break
  stats.update(selected=len(seeds),fitted=len(fitted));return seeds,stats


class SingleOutlierPipeline(SharedProposalMixin,LinearPipeline):
 """Stage-three primitives over the isolated rejected-linearization stage."""
 pass


class SharedOnlyPipeline(SharedProposalMixin,OriginalPipeline):
 """Independent primitive-only comparison with the original adapter."""
 pass
