"""Optional exact array preparation for unchanged outlier hypotheses only.

Frozen optimized pipeline is inherited. Original mean reduction order is kept
by packing retained residuals as contiguous rows, never subtracting from totals.
"""
from pathlib import Path
import sys
import numpy as np
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from pipeline_optimized import SingleOutlierPipeline as OptimizedPipeline


def outlier_hypotheses(types,ptypes,error,members,ss,tt,good):
    rows=np.flatnonzero(good)
    if not len(rows):return []
    n=len(types)
    # Same stable argsort independently along every original residual row.
    worst=np.argsort(-error[rows],axis=1,kind='stable')[:,:2]
    rows=np.repeat(rows,worst.shape[1])
    excluded=worst.reshape(-1)
    retained_counts=np.stack([(types==k).sum()-(types==k) for k in (0,1)],axis=1)
    member_counts=np.stack([(ptypes==k).sum(1) for k in (0,1)],axis=1)
    valid=np.all(retained_counts[excluded]<=member_counts[rows],axis=1)
    rows,excluded=rows[valid],excluded[valid]
    if not len(rows):return []
    order=np.broadcast_to(np.arange(n),(n,n))
    retained=order[~np.eye(n,dtype=bool)].reshape(n,n-1)
    # Boolean selection in the original creates a contiguous one-dimensional
    # row. Keep that layout/order for every mean, including pairwise summation.
    values=np.ascontiguousarray(error[rows[:,None],retained[excluded]])
    scores=values.mean(axis=1)
    finite=np.isfinite(scores)
    return [(float(score),int(members[i]),int(e),float(ss[i]),tt[i].copy())
            for i,e,score in zip(rows[finite],excluded[finite],scores[finite])]


class ProposalArraysMixin:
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
  for _,m,e,s,t in fitlist:
   row=fitter.fit(m,e,s,t,(.4,1.3),50.,20.)
   if row is not None:
    score,m,s,t,err,slots,keep=row
    fitted.append((score,m,e,s,t,err,slots,keep))
  fitted.sort(key=lambda x:(x[0],x[1],x[2]));seeds=[]
  for row,q in fitter.lift_fitted(fitted,H,limit,outlier=True):
   score,m,e,s,t,err,slots,keep=row
   seeds.append(dict(q=q.tolist(),family_id=int(r.base.member_family[m]),member_row=m,excluded_observation_index=e,retained_observation_indices=keep.tolist(),similarity_scale=s,similarity_translation=t.tolist(),coherent_fit_mse=score,coherent_fit_max=err,coherent_assignment=slots.tolist()))
  stats.update(selected=len(seeds),fitted=len(fitted));return seeds,stats


class SingleOutlierPipeline(ProposalArraysMixin,OptimizedPipeline):
 """Replace hypothesis preparation only; all existing runtime modules frozen."""
 pass
