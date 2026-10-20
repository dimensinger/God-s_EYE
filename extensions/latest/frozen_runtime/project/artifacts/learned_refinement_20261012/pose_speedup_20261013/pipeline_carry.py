"""Private validation carry, rejected linearization and proven final-guard reuse."""
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMBA_NUM_THREADS'):os.environ[key]='1'
import sys,time,copy
from pathlib import Path
import numpy as np
import torch
from scipy.optimize import linear_sum_assignment
from scipy.spatial.transform import Rotation
HERE=Path(__file__).resolve().parent
sys.path[:0]=[str(HERE),str(HERE.parent/'alignment_rescue_20261013'),str(HERE.parent)]
from pipeline_rescue import RescuedPipeline
from rescue import descriptors,observation_arrays,lift_q_fast_batch
from refine import assignment,physical_guard
from refine_exact import short_lm
from retrieval_carry import CarriedRetrievedCandidates
from model import encode,apply_update,geom

class SingleOutlierPipeline:
 def __init__(self,variant='spare',compact=None):
  if variant not in ('control','spare','reserve4','reserve8'):raise ValueError(variant)
  self.compact=copy.copy(compact or RescuedPipeline('compact'));self.variant=variant
  self.compact.base=copy.copy(self.compact.base);self.compact.rescue=copy.copy(self.compact.rescue)
  carried=CarriedRetrievedCandidates.from_existing(self.compact.base.retrieval)
  self.compact.base.retrieval=carried;self.compact.rescue.base=carried
 def warmup(self):return self.compact.warmup()
 def outlier_seeds(self,obs,types,H,limit):
  """Single shared index query; at most32 triangles,4 neighbors,32 shared fits."""
  r=self.compact.rescue;n=len(obs);d,code,anchor,L,quality=[v[0] for v in descriptors(obs[None],types[None])]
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
  selected=np.array(selected,dtype=int);entries=[];triples=[]
  for k in range(8):
   ii=selected[code[selected]==k]
   if not len(ii) or not len(r.ids[k]):continue
   dist,nn=r.trees[k].query(d[ii],k=4,workers=1);dist=np.asarray(dist).reshape(len(ii),-1);nn=np.asarray(nn).reshape(len(ii),-1)
   rr,cc=np.where(np.isfinite(dist));entries.extend(r.ids[k][nn[rr,cc]]);triples.extend(anchor[ii[rr]])
  stats=dict(query_triangles=len(selected),neighbor_entries=len(entries),shared_fits=0,selected=0)
  if not entries:return [],stats
  entries=np.array(entries);triples=np.array(triples);members=r.data['members'][entries]
  points=np.zeros((len(entries),10,2));ptypes=np.full((len(entries),10),-1)
  for i,m in enumerate(members):
   xy,ty=r.base.member_points(int(m));points[i,:len(xy)]=xy;ptypes[i,:len(ty)]=ty
  a=points[np.arange(len(entries))[:,None],r.data['anchors'][entries]];b=obs[triples];am=a.mean(1);bm=b.mean(1);aa=a-am[:,None]
  ss=np.sum(aa*(b-bm[:,None]),axis=(1,2))/np.maximum(np.sum(aa*aa,axis=(1,2)),1e-12);tt=bm-ss[:,None]*am
  error=((obs[None,:,None]-(ss[:,None,None]*points+tt[:,None])[:,None])**2).sum(-1)
  error=np.where(types[None,:,None]==ptypes[:,None],error,np.inf).min(-1)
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
 def infer(self,query):
  start=time.perf_counter()
  if tuple(query.get('image_size',(1920,1080)))!=(1920,1080):raise ValueError('Requires1920x1080')
  if len(query['points'])>64:raise ValueError('At most64 observations')
  if not all(np.isfinite(float(p['confidence'])) for p in query['points']):raise ValueError('Finite confidence required')
  base=self.compact.base;initial=base.retrieval(query);t1=time.perf_counter();retrieved=self.compact.rescue(query,initial);t2=time.perf_counter()
  obs,types,H=observation_arrays(query);K=H@geom.K;confidence=np.array([p['confidence'] for p in query['points']]);allseeds=[]
  for c in retrieved['candidates']:allseeds.append(dict(c,excluded_observation_index=None,retained_observation_indices=list(range(len(obs)))))
  original_count=len(allseeds);attempted=self.variant!='control' and len(obs)>=5
  reserve={'control':0,'spare':0,'reserve4':4,'reserve8':8}[self.variant]
  allowed=min(16,16-min(original_count,16-reserve)) if attempted else 0
  extra,ostats=self.outlier_seeds(obs,types,H,allowed) if allowed else ([],{})
  # Only replace original seeds when a real extra candidate exists.
  allseeds=allseeds[:16-len(extra)];seeds=allseeds+extra;t3=time.perf_counter();features=[];before=[]
  base.retrieval.begin_refinement(obs,types,K)
  for seed in seeds:
   ii=np.array(seed['retained_observation_indices']);q=np.array(seed['q']);a=base.retrieval.initial_assignment(q,ii)
   if a is None:a=assignment(q,obs[ii],types[ii],K)
   before.append(a);features.append(encode(q,obs[ii],types[ii],confidence[ii],a['uv'],a['visible'],K))
  t4=time.perf_counter();t5=t4;calls=0;pool=[];accepted=0
  if seeds:
   tensors=[torch.from_numpy(np.stack([f[j] for f in features])) for j in range(5)]
   if base.model.context_features==19:
    rr=Rotation.from_rotvec(np.array([s['q'][:3] for s in seeds])).as_matrix()[:,:,:2].reshape(-1,6).astype(np.float32);tensors[-1]=torch.cat([tensors[-1],torch.from_numpy(rr)],1)
   with torch.no_grad():raw=base.model(*tensors).numpy()
   calls=1;t5=time.perf_counter()
   for idx,(seed,d,a) in enumerate(zip(seeds,raw,before)):
    q=np.array(seed['q']);ii=np.array(seed['retained_observation_indices']);candidate=apply_update(q,d,K);chosen=q;new=a;chosen_guarded=False
    if physical_guard(candidate):
     trial=assignment(candidate,obs[ii],types[ii],K,perform_strict=False)
     if trial['cost']<a['cost']:chosen=candidate;new=trial;accepted+=1;chosen_guarded=True
    chosen,new,history=short_lm(chosen,obs[ii],types[ii],K,steps=3,initial=new)
    # Accepted states were checked before acceptance. With no accepted update,
    # chosen is the exact original copy and shares its guard result.
    parent_guarded=physical_guard(q);corrected_guarded=True if chosen_guarded or any(history) else parent_guarded
    for state,status,source,guarded in [(q,a,'parent',parent_guarded),(chosen,new,'corrected',corrected_guarded)]:
     if not guarded or not np.isfinite(status['cost']) or not status['strict']:continue
     pool.append(dict(q=state.tolist(),observation_cost=status['cost'],max_point_error_px=status['maxerror'],strict_inliers_5px=True,strict_all_observed_5px=seed['excluded_observation_index'] is None,excluded_observation_index=seed['excluded_observation_index'],retained_observation_indices=seed['retained_observation_indices'],source=source,parent_index=idx,family_id=seed['family_id'],member_row=seed['member_row']))
  t6=time.perf_counter()
  # No cross-count arbitrary penalty. Original all-point passing outputs precede additions.
  pool.sort(key=lambda p:(p['excluded_observation_index'] is not None,p['observation_cost'],p['parent_index'],p['source']))
  if self.variant in ('reserve4','reserve8'):
   original=[p for p in pool if p['excluded_observation_index'] is None];addition=[p for p in pool if p['excluded_observation_index'] is not None]
   # Four explicit output slots prevent a geometrically plausible old pool blocking rescue.
   quota=min(4,len(addition));pool=original[:16-quota]+addition[:quota]+original[16-quota:]+addition[quota:]
  output=[];seen=set()
  for c in pool:
   key=tuple(np.round(c['q'],9))
   if key not in seen:output.append(c);seen.add(key)
   if len(output)==16:break
  out=dict(id=query['id'],variant=self.variant,candidates=output,input_candidate_count=len(seeds),original_seed_count=original_count,kept_original_seed_count=len(allseeds),outlier_seed_count=len(extra),model_calls=calls,model_accepted=accepted,original_returned_family_count=len(initial['retrieval']['family_ids']),rescue=retrieved['rescue'],outlier_attempted=attempted,outlier=ostats,seed_provenance=seeds,pretruncation_passing_count=len(pool))
  self.last_reuse_counts=dict(base.retrieval.last_carry_counts,corrected_guard_reuses=len(seeds))
  out['timing_ms']=dict(original_retrieval=(t1-start)*1000,compact_rescue=(t2-t1)*1000,outlier_proposal=(t3-t2)*1000,refinement_output=(time.perf_counter()-t3)*1000,feature_and_initial_geometry=(t4-t3)*1000,nn_pack_and_forward=(t5-t4)*1000,decoding_refinement_checks=(t6-t5)*1000,sort_dedup_output=(time.perf_counter()-t6)*1000);out['timing_ms']['total']=(time.perf_counter()-start)*1000
  return out
