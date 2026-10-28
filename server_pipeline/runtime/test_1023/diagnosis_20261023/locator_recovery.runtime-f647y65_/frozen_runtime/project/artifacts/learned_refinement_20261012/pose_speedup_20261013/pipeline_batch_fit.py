"""Bounded final contender: independent coherent transform arithmetic batches.

All earlier modules stay frozen. Composes the accepted visible/proposal-array
path; unchanged fitting request order, lift order and public output contract.
"""
import sys,time
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from pipeline_visible import SingleOutlierPipeline as VisiblePipeline
from pipeline_fit import FittedAlignmentRescue
from pipeline_proposal_arrays import outlier_hypotheses
from batch_fit_primitives import BatchFitFrame
from rescue import observation_arrays


class BatchedAlignmentRescue(FittedAlignmentRescue):
    @classmethod
    def from_existing(cls,rescue):
        if isinstance(rescue,cls):return rescue
        instance=cls.__new__(cls)
        instance.__dict__.update(rescue.__dict__)
        instance.fit_frame=None
        return instance
    def fit_frame_for(self,obs,types):
        if self.fit_frame is None or not self.fit_frame.matches(obs,types):
            self.fit_frame=BatchFitFrame(self.fit_cache,obs,types)
        return self.fit_frame
    def __call__(self,query,initial=None):
        start=time.perf_counter();obs,types,H=observation_arrays(query);initial=initial if initial is not None else self.base(query)
        if initial['retrieval']['family_ids'] or len(obs)<4:
            initial['rescue']=dict(attempted=False);return initial
        t0=time.perf_counter();seeds,stats=self.proposals(obs,types);t1=time.perf_counter();fitted=[]
        fitter=self.fit_frame_for(obs,types)
        requests=[(m,None,s,t) for _,m,s,t in seeds]
        for row in fitter.fit_many(requests,self.scale_bounds,self.shift_bound,self.fit_error):
            if row is not None:fitted.append(row[:-1])
        fitted.sort(key=lambda a:(a[0],a[1]));selected=fitted[:16];t2=time.perf_counter();candidates=[];lift_failures=0
        for row,q in fitter.lift_fitted(selected,H,16):
            score,m,s,t,err,assignment=row
            candidates.append(dict(q=q.tolist(),family_id=int(self.base.member_family[m]),member_row=m,similarity_scale=s,similarity_translation=t.tolist(),similarity_center_shift=(t+(s-1)*160).tolist(),coherent_fit_mse=score,coherent_fit_max=err,coherent_assignment=assignment.tolist()))
        lift_failures=len(selected)-len(candidates)
        end=time.perf_counter();initial=dict(initial);initial['candidates']=candidates
        initial['rescue']=dict(attempted=True,**stats,matched_members=len(fitted),matched_families=len(set(int(self.base.member_family[r[1]]) for r in fitted)),selected=len(selected),physical_lift_failures=lift_failures,selected_families=len(set(int(self.base.member_family[r[1]]) for r in selected)),timing_ms=dict(index=(t1-t0)*1000,coherent_fit=(t2-t1)*1000,physical_lift=(end-t2)*1000,total=(end-t0)*1000))
        return initial


class BatchFitMixin:
 def __init__(self,*args,**kwargs):
  super().__init__(*args,**kwargs)
  self.compact.rescue=BatchedAlignmentRescue.from_existing(self.compact.rescue)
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
  hypotheses=outlier_hypotheses(types,ptypes,error,members,ss,tt,good)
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
  fitter=r.fit_frame_for(obs,types)
  requests=[(m,e,s,t) for _,m,e,s,t in fitlist]
  results=fitter.fit_many(requests,(.4,1.3),50.,20.)
  for request,row in zip(requests,results):
   if row is not None:
    score,m,s,t,err,slots,keep=row;e=request[1]
    fitted.append((score,m,e,s,t,err,slots,keep))
  fitted.sort(key=lambda x:(x[0],x[1],x[2]));seeds=[]
  for row,q in fitter.lift_fitted(fitted,H,limit,outlier=True):
   score,m,e,s,t,err,slots,keep=row
   seeds.append(dict(q=q.tolist(),family_id=int(r.base.member_family[m]),member_row=m,excluded_observation_index=e,retained_observation_indices=keep.tolist(),similarity_scale=s,similarity_translation=t.tolist(),coherent_fit_mse=score,coherent_fit_max=err,coherent_assignment=slots.tolist()))
  stats.update(selected=len(seeds),fitted=len(fitted));return seeds,stats


class SingleOutlierPipeline(BatchFitMixin,VisiblePipeline):
 pass
