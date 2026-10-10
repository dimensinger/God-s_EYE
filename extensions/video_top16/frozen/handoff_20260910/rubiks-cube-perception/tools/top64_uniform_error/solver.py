from __future__ import annotations
from dataclasses import dataclass,asdict
import itertools, math, time, hashlib
import cv2
import numpy as np
from tools.a192_pose_iou_validation.d4_adapter import _modules,_solver_constants
from tools.a192_pose_iou_validation.robust_d4_adapter import _solve_square_roots,_candidate_q,_geometry_distance as _geometry_distance_impl
from tools.a192_pose_iou_validation.robust_d4_matching import match_anonymous
from tools.a192_pose_iou_validation.robust_d4_refine import project_state,refine_state,_scaled_matching_jacobian
from tools.a192_pose_iou_validation.periodic_angles import canonicalize_q_angles
from tools.a192_pose_iou_validation.middle_center_refine import refine_middle
from tools.a192_pose_iou_validation.candidate_visibility import ACTIVE_IMAGE
from tools.a192_pose_iou_validation.robust_d4_refine import match_state
from .candidate_fill import prior_items
from .contracts import validate_observation
# Step B0 profiling: pure counters/timers that never alter a computation.  They
# only describe where the fill/select time goes so an optimization targets the
# real hotspot instead of the aggregate "fill/select" bucket.
from .profiling import PROFILE as _PROFILE, reset as _profile_reset
from .recall_improve.lineage import item_summary as _item_summary, stable_id as _stable_id

def _counted_distance(left,right):
 _PROFILE["distance_calls"]+=1
 return _geometry_distance_impl(left,right)

@dataclass
class WorkBudget:
 system_solve_limit:int; raw_root_limit:int; refine_limit:int; local_seed_limit:int
 system_solves:int=0; raw_roots:int=0; refinements:int=0; function_evaluations:int=0; local_seeds:int=0
 def take_system(self):
  if self.system_solves>=self.system_solve_limit:return False
  self.system_solves+=1;return True
 def take_root(self):
  if self.raw_roots>=self.raw_root_limit:return False
  self.raw_roots+=1;return True
 def take_refine(self):
  if self.refinements>=self.refine_limit:return False
  self.refinements+=1;return True

def canonical_points(x,limit=32):
 x=np.asarray(x,float).reshape(-1,2); x=x[np.lexsort((x[:,1],x[:,0]))] if len(x) else x
 if len(x)<=limit:return x,0
 selected=[0]; distance=np.full(len(x),np.inf)
 while len(selected)<limit:
  distance=np.minimum(distance,np.linalg.norm(x-x[selected[-1]],axis=1)); distance[selected]=-1
  selected.append(int(np.argmax(distance)))
 return x[selected],len(x)-limit

def _subset_quality(x,subset):
 p=x[list(subset)]; hull=cv2.convexHull(p.astype(np.float32)); area=abs(cv2.contourArea(hull)); d=np.linalg.norm(p[:,None]-p[None],axis=2); d[d==0]=np.inf
 return (-area,-float(d.min()),subset)

def _item(q,v,c,K,geometry,source,key,align=None):
 pv,pc=project_state(q,K,geometry); m=match_state(q,v,c,K,geometry,3.,3.,saturation_radius_px=3.,correct_radius_px=5.)
 return {"q":q,"projected_vertices":pv,"projected_centers":pc,"match":m,"cost":m.cost_per_observation,"max_residual_px":max(m.vertices.distances_px+m.centers.distances_px,default=np.inf),"source":source,"source_key":key,"align":align,"refined":False,"nfev":0}

def _rank(item):
 m=item["match"]; return (-(m.vertices.correct_count+m.centers.correct_count),float(item["cost"]),str(item["source_key"]))

_MISSING=object()
_NAN_ROW=np.full(2,np.nan)

def _centroid(item,key,slot):
 # Mean of a projected point set. It is cached on the item because the same
 # candidate is compared against every entry already kept. An empty projection
 # becomes NaN rather than None: NaN never compares above tol, so such an entry
 # is never skipped and still reaches the exact Hungarian test below.
 cached=item.get(slot,_MISSING)
 if cached is _MISSING:
  points=item[key];cached=_NAN_ROW if len(points)==0 else points.mean(axis=0);item[slot]=cached
 return cached

# Geometry legality of a candidate state (contract change 2026-09-17).
#
# Every emitted candidate must be a legal state: the real projection model has
# to put all 14 model points (8 dynamic corners + 6 centres) in front of the
# camera. The frozen solver never checked this, so its algebraic path could
# return states that project to nonsense -- the frozen dev predictions carry
# 1246 such candidates (1234 from the D4 root enumeration, 12 from local fill),
# all of which the renderer then refuses. They are not back-filled priors, so
# the filter has to cover the whole pool, not just the prior tail.
#
# The minimum depth is cached on the item: the prior-fill loop re-examines the
# same pool on every doubling step, and the value never changes.
DEPTH_ATOL=1e-9

def _min_depth(item,geometry):
 cached=item.get("_min_depth",_MISSING)
 if cached is _MISSING:
  q=np.asarray(item["q"],float)
  rotation=cv2.Rodrigues(q[:3].reshape(3,1))[0]
  points=np.vstack([np.asarray(geometry.get_dynamic_corners(
    "z",float(np.degrees(q[6])),float(np.degrees(q[7]))),float),
    np.asarray(geometry.CENTERS_3D,float)])
  cached=float((points@rotation.T+q[3:6])[:,2].min());item["_min_depth"]=cached
 return cached

def _legal(item,geometry):
 return _min_depth(item,geometry)>DEPTH_ATOL

def _legal_only(items,geometry):
 return [item for item in items if _legal(item,geometry)]

def _distinct_impl(items,tol=.5):
 # The lower bound is applied as one broadcast over every already-kept centroid
 # instead of one Python iteration per pair: on real frames 99% of the ~267k
 # pairs are decided here, so the per-pair interpreter overhead dominated the
 # handful of Hungarian calls that survive. `near` is the kept indices that
 # could not be ruled out, in ascending order, so the first duplicate found --
 # and therefore the output -- is exactly the one the per-pair loop found.
 out=[];kept=[];kcv=np.empty((0,2));kcc=np.empty((0,2))
 for item in sorted(items,key=_rank):
  cv=_centroid(item,"projected_vertices","_cv");cc=_centroid(item,"projected_centers","_cc")
  duplicate=False
  if len(kept):
   _PROFILE["distinct_pairs"]+=len(kept)
   near=np.flatnonzero(~((np.abs(cv-kcv).max(axis=1)>tol)|(np.abs(cc-kcc).max(axis=1)>tol)))
   for j in near:
    o=kept[j]
    if _counted_distance(item["projected_vertices"],o["projected_vertices"])<=tol and _counted_distance(item["projected_centers"],o["projected_centers"])<=tol:
     duplicate=True;break
  if duplicate:continue
  out.append(item);kept.append(item);kcv=np.vstack((kcv,cv[None]));kcc=np.vstack((kcc,cc[None]))
 return out

def _distinct(items,tol=.5):
 started=time.perf_counter()
 try:return _distinct_impl(items,tol)
 finally:
  _PROFILE["distinct_calls"]+=1;_PROFILE["distinct_ms"]+=1000.0*(time.perf_counter()-started)

def _generate_initial(v,c,K,budget,route_mode="first",root_records=None,trace=None,
                      periodic_angles=True,schedule_mode="legacy"):
 if len(v)<4 or not len(c): return [],{"caught_failures":0,"quartets":0}
 unknown,projective,geometry=_modules(); bank,orbits=_solver_constants(); bearings_fn=__import__("cube_pnp_polynomial").image_bearings; proto=__import__("cube_pnp_prototype")
 subsets=sorted(itertools.combinations(range(len(v)),4),key=lambda s:_subset_quality(v,s)); out=[]; failures=0
 # Round-robin across quartets. A bounded run must not spend its complete orbit
 # budget on the first observed quartet when redundant points are available.
 tasks=[];scheduled=set()
 if schedule_mode=='balanced_512' and budget.system_solve_limit>=512:
  # First 256: eight strong geometric quartets receive 32 different D4
  # assignments each.  The placeholder tail is replaced after observing this
  # fixed first phase; no GT or frame identity is consulted.
  head=subsets[:8]
  for step in range(32):
   for si,subset in enumerate(head):
    oi=(step+si*67)%len(orbits);tasks.append((si,subset,oi));scheduled.add((si,oi))
  tasks.extend([(0,subsets[0],0)]*256)
 # With enough budget, completely cover two high-quality quartets, then use
 # the remaining calls round-robin. This still prevents one quartet consuming
 # the whole run while guaranteeing useful complete D4 coverage.
 if schedule_mode!='balanced_512' and budget.system_solve_limit>=2*len(orbits):
  for si,subset in enumerate(subsets[:2]):
   for oi in range(len(orbits)):tasks.append((si,subset,oi));scheduled.add((si,oi))
 if schedule_mode!='balanced_512':
  for orbit_step in range(len(orbits)):
   for si,subset in enumerate(subsets):
    oi=(orbit_step+si*67)%len(orbits)
    if (si,oi) not in scheduled:tasks.append((si,subset,oi));scheduled.add((si,oi))
 # GTR-R1 lineage. Write-only: the schedule above is already fixed.
 if trace is not None:
  trace.emit("S0",{"event":"SCHEDULE","n_observed_vertices":int(len(v)),"n_observed_centers":int(len(c)),"n_quartets":len(subsets),"n_orbits":len(orbits),"n_tasks":len(tasks),"quartet_top5":[[int(x) for x in s] for s in subsets[:5]],"system_solve_limit":budget.system_solve_limit,"two_quartet_prepass":bool(budget.system_solve_limit>=2*len(orbits)),"route_mode":route_mode,"observation_early_stop_active":True})
 systems_attempted=0
 for si,subset,oi in tasks:
  if not budget.take_system():
   if trace is not None:
    trace.emit("S0",{"event":"BUDGET_EXHAUSTED","systems_attempted":systems_attempted,"n_tasks":len(tasks)})
   return out,{"caught_failures":failures,"quartets":len(set(str(x[0]) for x in tasks[:budget.system_solves]))}
  systems_attempted+=1
  corners=v[list(subset)];bearings=bearings_fn(corners,K)
  orbit=orbits[oi]; system=unknown.build_assignment_system(corners,orbit.representative,K)
  try: roots=np.concatenate(_solve_square_roots(system,projective,bank,route_mode))
  except (ArithmeticError,RuntimeError,ValueError,np.linalg.LinAlgError,FloatingPointError):
   failures+=1
   if trace is not None: trace.emit("S1",{"si":si,"oi":oi,"status":"TEMPLATE_FAILED","n_complex_roots":0})
   continue
  refs=unknown.refs_for_assignment(orbit.representative)
  stats={"n_near_real":0,"n_nonpositive":0,"n_pose_failed":0,"n_split_failed":0,"n_split_angle_rejected":0,"n_candidates":0}
  for ri,z in enumerate(roots):
   imag_ratio=float(np.max(np.abs(z.imag)/(1+np.abs(z.real))))
   if imag_ratio>1e-6:continue
   stats["n_near_real"]+=1
   root=z.real
   if np.any(root[:4]<=0) or not np.all(np.isfinite(root)):
    stats["n_nonpositive"]+=1
    if trace is not None: trace.emit("S1",{"si":si,"oi":oi,"ri":ri,"status":"ROOT_NONPOSITIVE","imag_ratio":imag_ratio,"min_root_component":float(np.min(root[:4]))})
    continue
   phi=math.degrees(math.atan2(root[5],root[4])); obj=unknown.quotient_corner_points(refs,phi)
   qr,t,align=proto._recover_pose(obj,root[:4,None]*bearings)
   if not np.all(np.isfinite(qr)) or not np.all(np.isfinite(t)):
    stats["n_pose_failed"]+=1
    if trace is not None: trace.emit("S1",{"si":si,"oi":oi,"ri":ri,"status":"POSE_RECOVERY_FAILED","imag_ratio":imag_ratio})
    continue
   if root_records is not None: root_records.append((subset,oi,ri,float(align)))
   for ci,center in enumerate(c):
    for identity in (2,3,4,5):
     try: split=unknown.split_layer_angles_from_center(center,identity,K,qr,t,phi)
     except (ArithmeticError,ValueError,np.linalg.LinAlgError):
      stats["n_split_failed"]+=1; continue
     if not np.isfinite(split.theta1_deg+split.theta2_deg) or max(abs(split.theta1_deg),abs(split.theta2_deg))>65:
      stats["n_split_angle_rejected"]+=1; continue
     if periodic_angles:
      # Construct base rotation from RAW split angle first. Wrapping before
      # _candidate_q would incorrectly rotate the middle layer too.
      q=canonicalize_q_angles(_candidate_q(qr,t,split.theta1_deg,split.theta2_deg))
     else:
      q=_candidate_q(qr,t,float(np.clip(split.theta1_deg,-45,45)),float(np.clip(split.theta2_deg,-45,45)))
     try: item=_item(q,v,c,K,geometry,"D4/original",("d4",subset,oi,ri,ci,identity),align=align)
     except Exception:continue
     out.append(item); stats["n_candidates"]+=1
     if trace is not None:
      lid=_stable_id(trace.input_fp,"D4/original",("d4",subset,oi,ri,ci,identity)); item["_lid"]=lid
      trace.emit("S2S3",{"id":lid,"si":si,"oi":oi,"ri":ri,"ci":ci,"identity":int(identity),"quartet":[int(x) for x in subset],"theta1_raw":float(split.theta1_deg),"theta2_raw":float(split.theta2_deg),"theta1_used":float(np.degrees(q[6])),"theta2_used":float(np.degrees(q[7])),"angle_clipped":bool(not periodic_angles and (abs(split.theta1_deg)>45 or abs(split.theta2_deg)>45)),"angle_wrapped":bool(periodic_angles and (abs(split.theta1_deg)>45 or abs(split.theta2_deg)>45)),**_item_summary(item,geometry=geometry,legal_fn=_legal)})
   if out and any(item["max_residual_px"]<=1e-3 for item in out):
    ordered=sorted(out,key=_rank)
    if trace is not None:
     trace.emit("S1",{"si":si,"oi":oi,"ri":None,"status":"SOLVED_EARLY_STOP","n_complex_roots":int(len(roots)),**stats})
     trace.emit("S3_prune",{"reason":"EARLY_STOP_RAW_ROOT_LIMIT","pool_before":len(out),"kept":int(min(len(out),budget.raw_root_limit)),"dropped_ids":[it.get("_lid") for it in ordered[budget.raw_root_limit:]],"trigger":"max_residual_px<=1e-3","quartets_completed":si+1})
    out=ordered[:budget.raw_root_limit]
    budget.raw_roots=len(out)
    return out,{"caught_failures":failures,"quartets":si+1}
  if trace is not None:
   trace.emit("S1",{"si":si,"oi":oi,"ri":None,"status":"SOLVED","n_complex_roots":int(len(roots)),**stats})
  # raw_root_limit is a retained-pool limit, not permission to stop exploring
  # the remaining bounded systems. Keep the strongest scored raw pool. Exact
  # geometric de-duplication is deferred to final selection; doing an O(pool^2)
  # Hungarian pass after every algebraic system defeats the bound.
  if len(out)>budget.raw_root_limit:
   ordered=sorted(out,key=_rank)
   if trace is not None:
    trace.emit("S3_prune",{"reason":"POOL_OVER_RAW_ROOT_LIMIT","pool_before":len(out),"kept":int(budget.raw_root_limit),"dropped_ids":[it.get("_lid") for it in ordered[budget.raw_root_limit:]]})
   out=ordered[:budget.raw_root_limit]
  budget.raw_roots=len(out)
  if schedule_mode=='balanced_512' and systems_attempted==256:
   # Rank quartets by the best observation-only candidate seen in phase one.
   best={}
   for item in out:
    key=item.get('source_key');subset=tuple(key[1]) if key and key[0]=='d4' else None
    if subset in subsets:
     si=subsets.index(subset);best[si]=min(best.get(si,(float('inf'),)),_rank(item))
   exploit=sorted(range(min(8,len(subsets))),key=lambda si:(best.get(si,(float('inf'),)),si))[:4]
   tail=[]
   def add_for(indices,limit):
    step=0
    while len(tail)<limit and step<len(orbits):
     for qi in indices:
      oi=(32+step+qi*67)%len(orbits)
      if (qi,oi) not in scheduled:
       tail.append((qi,subsets[qi],oi));scheduled.add((qi,oi))
       if len(tail)>=limit:break
     step+=1
   add_for(exploit,192)
   # Reserve 64 calls for breadth across every available quartet.
   target=256
   step=0
   while len(tail)<target and step<len(orbits):
    for qi in range(len(subsets)):
     oi=(step+qi*67)%len(orbits)
     if (qi,oi) not in scheduled:
      tail.append((qi,subsets[qi],oi));scheduled.add((qi,oi))
      if len(tail)>=target:break
    step+=1
   tasks[256:]=tail[:256]
 return out,{"caught_failures":failures,"quartets":len(subsets)}

def _local_seeds(items,v,c,K,budget,periodic_angles=True):
 _,_,geometry=_modules(); out=[]; scales=np.array([np.radians(1.)]*3+[.03]*3+[np.radians(1.)]*2)
 for parent in _distinct(items)[:8]:
  if budget.local_seeds>=budget.local_seed_limit:break
  J=_scaled_matching_jacobian(parent["q"],v,c,K,geometry,parent["match"],3.,3.)
  if J.size==0:continue
  _,_,vt=np.linalg.svd(J,full_matrices=False)
  for direction in vt[-2:]:
   for sign in (-1,1):
    for target in (.5,1.,2.):
     if budget.local_seeds>=budget.local_seed_limit:break
     dq=direction*scales; pv0,pc0=parent["projected_vertices"],parent["projected_centers"]
     try:
      p1,p2=project_state(parent["q"]+dq,K,geometry); sensitivity=max(np.linalg.norm(p1-pv0,axis=1).max(),np.linalg.norm(p2-pc0,axis=1).max(),1e-9)
      step=min(target/sensitivity,5.); q=parent["q"]+sign*step*dq
      if q[5]<=.05:continue
      if periodic_angles:q=canonicalize_q_angles(q)
      elif np.any(np.abs(q[6:])>np.pi/4):continue
      out.append(_item(q,v,c,K,geometry,"local_fill",("local",str(parent["source_key"]),sign,target))); budget.local_seeds+=1
     except Exception:continue
 return out

def _vector_fingerprint(item):
 # A pool item is scored by every round of the incremental prior loop, but its
 # projection never changes, so the sorted vector and its 0.25 px fingerprint
 # are computed once and cached on the item.
 cached=item.get("_vf")
 if cached is None:
  blocks=[]
  for p in (item["projected_vertices"],item["projected_centers"]):
   order=np.lexsort((p[:,1],p[:,0]));blocks.append(p[order].reshape(-1))
  vector=np.concatenate(blocks)
  cached=(vector,np.rint(vector/.25).astype(np.int32).tobytes());item["_vf"]=cached
 return cached

def _select_candidates_impl(items,K,limit=16,score_slots=16):
 items=sorted(items,key=_rank);vectors=[];fingerprints=[];selected=[];seen=set()
 for item in items:
  vector,fingerprint=_vector_fingerprint(item);vectors.append(vector);fingerprints.append(fingerprint)
 for i in range(len(items)):
  if fingerprints[i] in seen:continue
  selected.append(i);seen.add(fingerprints[i])
  if len(selected)>=score_slots:break
 while len(selected)<limit:
  candidates=[i for i in range(len(items)) if i not in selected and fingerprints[i] not in seen]
  if not candidates:break
  # Anonymous model-point projections cheaply spread the reserved tail. Exact
  # white-shell aliases share this vector fingerprint and are rejected above.
  pick=max(candidates,key=lambda i:min(float(np.max(np.abs(vectors[i]-vectors[j]))) for j in selected))
  selected.append(pick);seen.add(fingerprints[pick])
 # A white-shell symmetry has the same unordered projected vertices/centres
 # and therefore the same 0.25px fingerprint. Treating any collision as a
 # duplicate is conservative: it can retain fewer states, never fake diversity.
 return [items[i] for i in selected[:limit]]

def _select_bounded_diverse_impl(items,limit=16,score_slots=4,
                                 separation_px=3.,representative_limit=32,
                                 support_slack=1):
 """One bounded scan: keep score leaders, then distinct projected shapes.

 The cached vector contains all anonymous corners and centres, so middle-layer
 directions that share the same outer corners remain distinguishable.  The
 representative cap prevents a quadratic pass over the full retained pool.
 """
 if limit<=0 or not items:return []
 ordered=sorted(items,key=_rank)
 packed=[_vector_fingerprint(item) for item in ordered]
 vectors=np.stack([entry[0] for entry in packed]);fingerprints=[entry[1] for entry in packed]
 support=np.asarray([item['match'].vertices.correct_count+
                     item['match'].centers.correct_count for item in ordered])
 selected=[];representatives=[]
 def append(index):
  selected.append(index);representatives.append(index)
 for i in range(len(ordered)):
  if len(selected)>=min(limit,max(0,score_slots)):break
  if fingerprints[i] in {fingerprints[j] for j in selected}:continue
  append(i)
 if not selected:append(0)
 threshold=int(support[0])-int(support_slack)
 for i in range(len(ordered)):
  if len(representatives)>=representative_limit:break
  if i in selected or support[i]<threshold:continue
  if all(np.max(np.abs(vectors[i]-vectors[j]))>separation_px for j in representatives):
   representatives.append(i)
 # Pick among at most 32 representatives, so the farthest-point tail is cheap.
 remaining=[i for i in representatives if i not in selected]
 while len(selected)<limit and remaining:
  pick=max(remaining,key=lambda i:(min(float(np.max(np.abs(vectors[i]-vectors[j])))
                                      for j in selected),-i))
  selected.append(pick);remaining.remove(pick)
 # A sparse pool may have fewer shape groups. Fill from score order without
 # emitting the same sub-pixel projection twice.
 for i in range(len(ordered)):
  if len(selected)>=limit:break
  if i in selected:continue
  if any(np.max(np.abs(vectors[i]-vectors[j]))<=.25 for j in selected):continue
  selected.append(i)
 return [ordered[i] for i in selected]

def _select_candidates(items,K,limit=16,score_slots=16):
 started=time.perf_counter()
 try:return _select_candidates_impl(items,K,limit,score_slots)
 finally:
  _PROFILE["select64_calls"]+=1;_PROFILE["select64_ms"]+=1000.0*(time.perf_counter()-started)

def _select_configured(items,K,cfg):
 if cfg.get('candidate_diversity',False):
  started=time.perf_counter()
  try:return _select_bounded_diverse_impl(
      items,cfg['final_limit'],cfg.get('diversity_score_slots',4),
      cfg.get('diversity_separation_px',3.),
      cfg.get('diversity_representative_limit',32),
      cfg.get('diversity_support_slack',1))
  finally:
   _PROFILE['select64_calls']+=1
   _PROFILE['select64_ms']+=1000.0*(time.perf_counter()-started)
 return _select_candidates(items,K,cfg['final_limit'],cfg['score_slots'])

def _has_correct_side_center(item,geometry):
 cm=item['match'].centers
 centers=np.asarray(geometry.CENTERS_3D,float)
 return any(j is not None and ok and np.linalg.norm(centers[j,:2])>1e-9
            for j,ok in zip(cm.predicted_indices,cm.correct_flags))

def _middle_angle_sweep(parents,v,c,K,geometry,cfg,started):
 """A few fully checked middle-layer alternatives under one frame budget."""
 if not cfg.get('enable_middle_angle_sweep',False):return [],{'attempted':0,'accepted':0,'elapsed_ms':0.}
 limit=int(cfg.get('middle_angle_sweep_limit',4));budget_ms=float(cfg.get('middle_angle_sweep_budget_ms',8.))
 deltas=tuple(float(x) for x in cfg.get('middle_angle_sweep_degrees',(-30.,30.,-15.,15.,-45.)))
 seeds=[]
 for item in parents:
  if item['source']=='global_prior' or item['match'].vertices.correct_count<4 or _has_correct_side_center(item,geometry):continue
  vector=_vector_fingerprint(item)[0][:16]
  if all(np.max(np.abs(vector-other[1]))>3. for other in seeds):seeds.append((item,vector))
  if len(seeds)>=2:break
 tasks=[(parent,delta) for delta in deltas for parent,_ in seeds]
 children=[];attempted=0
 for parent,delta_deg in tasks:
  if attempted>=limit or 1000.*(time.perf_counter()-started)>=budget_ms:break
  delta=np.radians(delta_deg);q=parent['q'].copy();R=cv2.Rodrigues(q[:3])[0]
  q[:3]=cv2.Rodrigues(R@cv2.Rodrigues(np.array([0.,0.,delta]))[0])[0].ravel()
  q[6]+=delta;q[7]-=delta;q=canonicalize_q_angles(q);attempted+=1
  try:child=_item(q,v,c,K,geometry,'middle_sweep',('middle_sweep',str(parent['source_key']),delta_deg))
  except Exception:continue
  if not _legal(child,geometry):continue
  child['nfev']=0;children.append(child)
 return children,{'attempted':attempted,'accepted':len(children),
                   'elapsed_ms':1000.*(time.perf_counter()-started)}

def solve_observation(record,cfg,trace=None):
 token=ACTIVE_IMAGE.set(tuple(record['image_size']) if cfg.get('self_visibility',True) else None)
 try:return _solve_observation_impl(record,cfg,trace)
 finally:ACTIVE_IMAGE.reset(token)

def _solve_observation_impl(record,cfg,trace=None):
 started=time.perf_counter(); validate_observation(record); _profile_reset(); K=np.asarray(record["K"],float); image=record["image_size"]
 vr=np.asarray(record["vertices_xy"],float).reshape(-1,2); cr=np.asarray(record["centers_xy"],float).reshape(-1,2); v,vt=canonical_points(vr); c,ct=canonical_points(cr)
 budget=WorkBudget(cfg["system_solve_limit"],cfg["raw_root_limit"],cfg["refine_limit"],cfg["local_seed_limit"])
 periodic_angles=cfg.get('periodic_angles',True)
 t=time.perf_counter(); initial,diag=_generate_initial(v,c,K,budget,cfg.get("route_mode","first"),trace=trace,periodic_angles=periodic_angles,schedule_mode=cfg.get('schedule_mode','legacy')); initial_ms=1000*(time.perf_counter()-t)
 diag['angle_parameterization']='continuous_then_quarter_turn_wrap' if periodic_angles else 'legacy_clipped_45'
 _,_,geometry=_modules(); refined=[]; t=time.perf_counter()
 # GTR-R1 lineage: one S4 record per initial item, so "kept for refine",
 # "dropped by dedup" and "not in the seed budget" are all visible.  The
 # _distinct call itself is unchanged and still happens exactly once.
 distinct_initial=_distinct(initial)
 if trace is not None:
  distinct_ids={id(it) for it in distinct_initial}
  seed_ids={id(it) for it in distinct_initial[:cfg["refine_limit"]]}
  for item in initial:
   lid=item.get("_lid") or _stable_id(trace.input_fp,item["source"],item["source_key"]); item.setdefault("_lid",lid)
   trace.emit("S4",{"id":lid,"in_distinct_pool":bool(id(item) in distinct_ids),"refine_seed":bool(id(item) in seed_ids),"reason":("REFINE_SEED" if id(item) in seed_ids else ("IN_POOL_NOT_SEEDED" if id(item) in distinct_ids else "DEDUP_REMOVED")),**_item_summary(item,geometry=geometry,legal_fn=_legal)})
 if cfg.get("enable_refine",True):
  for item in distinct_initial[:cfg["refine_limit"]]:
   if not budget.take_refine():break
   result=refine_state(item["q"],vr,cr,K,geometry,vertex_sigma=3.,center_sigma=3.,saturation_radius_px=3.,correct_radius_px=5.,max_outer=cfg["max_outer"],max_nfev=cfg["max_nfev"],periodic_angles=periodic_angles); budget.function_evaluations+=result.function_evaluations
   if result.success:
    ri=_item(result.q,vr,cr,K,geometry,"refined",("refined",str(item["source_key"])));ri["refined"]=True;ri["nfev"]=result.function_evaluations;refined.append(ri)
    if trace is not None:
     pid=item.get("_lid"); cid=_stable_id(trace.input_fp,"refined",ri["source_key"],pid or ""); ri["_lid"]=cid
     trace.emit("S5",{"parent_id":pid,"child_id":cid,"success":True,"nfev":int(result.function_evaluations),"parent":_item_summary(item,geometry=geometry,legal_fn=_legal),"child":_item_summary(ri,geometry=geometry,legal_fn=_legal)})
   elif trace is not None:
    trace.emit("S5",{"parent_id":item.get("_lid"),"child_id":None,"success":False,"nfev":int(result.function_evaluations),"parent":_item_summary(item,geometry=geometry,legal_fn=_legal)})
 refine_ms=1000*(time.perf_counter()-t); t=time.perf_counter(); local=_local_seeds(initial+refined,vr,cr,K,budget,periodic_angles=periodic_angles)
 local_ms=1000*(time.perf_counter()-t)
 if trace is not None:
  for item in local:
   lid=_stable_id(trace.input_fp,"local_fill",item["source_key"]); item["_lid"]=lid
   trace.emit("S2S3",{"id":lid,"si":None,"oi":None,"ri":None,"ci":None,"identity":None,"quartet":None,"theta1_raw":float(np.degrees(item["q"][6])),"theta2_raw":float(np.degrees(item["q"][7])),"theta1_used":float(np.degrees(item["q"][6])),"theta2_used":float(np.degrees(item["q"][7])),"angle_clipped":False,"proposal":"local_fill",**_item_summary(item,geometry=geometry,legal_fn=_legal)})
 pool=initial+refined+local; prior=[]; count=cfg["prior_initial"]; consumed=0
 # Incremental prior fill. The Sobol sequence is nested, so appending rows
 # [consumed, count) produces exactly the list a full prior_items(count) call
 # would, in the same order; the previously built prior items are reused and
 # only the newly appended ones are projected and matched.
 legal_pool=[]
 while True:
  legal_pool=_legal_only(pool+prior,geometry)
  # The pre-repair pass only supplies parents.  Diversity is applied once,
  # after all optional children exist, so its bounded cost is not paid twice.
  final=_select_candidates(legal_pool,K,cfg['final_limit'],cfg['score_slots'])
  if len(final)>=cfg["final_limit"] or count>cfg["prior_max"]:break
  prior=prior+prior_items(vr,cr,K,image,count,start=consumed); consumed=count; count*=2
 fill_ms=1000*(time.perf_counter()-t)
 # Observation-only final repair. Original pool remains in the competition.
 t=time.perf_counter(); middle_stats={'attempted':0,'accepted':0};before_middle=list(final)
 children=[]
 if cfg.get('enable_middle_center_refine',True):
  for parent in final:
   if middle_stats['attempted']>=cfg.get('middle_center_limit',4):break
   if parent['source']=='global_prior' or parent['match'].vertices.correct_count<4:continue
   cm=parent['match'].centers
   useful=any(j is not None and np.linalg.norm(np.asarray(geometry.CENTERS_3D)[j,:2])>1e-9 and 3.<d<=15. for j,d in zip(cm.predicted_indices,cm.distances_px))
   if not useful:continue
   middle_stats['attempted']+=1
   correction=refine_middle(parent['q'],cr,K,geometry,cm)
   if correction is None:continue
   child=_item(correction['q'],vr,cr,K,geometry,'middle_center',('middle_center',str(parent['source_key'])))
   old_support=parent['match'].vertices.correct_count+parent['match'].centers.correct_count
   new_support=child['match'].vertices.correct_count+child['match'].centers.correct_count
   if not _legal(child,geometry) or new_support<old_support or child['cost']>=parent['cost']-1e-9:continue
   child['nfev']=correction['evaluations'];children.append(child);middle_stats['accepted']+=1
   if trace is not None:
    lid=_stable_id(trace.input_fp,'middle_center',child['source_key']);child['_lid']=lid
    trace.emit('S5',{'parent_id':parent.get('_lid'),'child_id':lid,'success':True,'delta_deg':correction['delta_deg'],'proposal':'middle_center',**_item_summary(child,geometry=geometry,legal_fn=_legal)})
 if children:
   pool+=children;legal_pool+=children
 extra_started=time.perf_counter();sweep,sweep_stats=_middle_angle_sweep(
     final,vr,cr,K,geometry,cfg,extra_started)
 if sweep:
  pool+=sweep;legal_pool+=sweep
 diag['middle_angle_sweep']=sweep_stats
 if cfg.get('candidate_diversity',False):
  # Stage B showed no recovery from revisiting hundreds of lower-ranked pool
  # items.  Restrict this pass to the frozen baseline Top16 plus at most four
  # fully checked angle alternatives: bounded work, and no unrelated tail can
  # displace an established candidate.
  final=_select_configured(final+sweep,K,cfg)
 elif children:
  final=_select_candidates(legal_pool,K,cfg['final_limit'],cfg['score_slots'])
 diag['candidate_diversity_extra_ms']=1000.*(time.perf_counter()-extra_started)
 middle_stats['elapsed_ms']=1000*(time.perf_counter()-t)
 diag['middle_center_refinement']=middle_stats
 if len(final)>cfg["final_limit"]:raise RuntimeError(f"selection returned more than {cfg['final_limit']} candidates")
 # Contract change 2026-09-17: fewer than ``final_limit`` *legal* candidates is a
 # reported shortfall, not a failure.  The empty slots stay empty; the frozen
 # behaviour of raising here would have forced illegal states back in to fill
 # the quota, which is exactly what the change removes.
 empty_slots=cfg["final_limit"]-len(final)
 if trace is not None:
  selected_ids=set(id(it) for it in final)
  legal_ids=set(id(it) for it in legal_pool)
  for rank,item in enumerate(final,1):
   trace.emit("S6",{"id":item.get("_lid"),"decision":"SELECTED","rank":rank,"in_legal_pool":True,**_item_summary(item,geometry=geometry,legal_fn=_legal)})
  for item in pool:
   if id(item) in selected_ids:continue
   trace.emit("S6",{"id":item.get("_lid"),"decision":"NOT_SELECTED_TOP16","rank":None,"in_legal_pool":bool(id(item) in legal_ids),**_item_summary(item,geometry=geometry,legal_fn=_legal)})
  for item in prior:
   if id(item) in selected_ids:continue
   lid=item.get("_lid") or _stable_id(trace.input_fp,item["source"],item["source_key"]); item["_lid"]=lid
   trace.emit("S6",{"id":lid,"decision":"NOT_SELECTED_TOP16","rank":None,"in_legal_pool":True,"proposal":"global_prior",**_item_summary(item,geometry=geometry,legal_fn=_legal)})
  trace.emit("S6",{"event":"SELECTION_SUMMARY","evidence_pool":len(pool),"legal_pool":len(legal_pool),"prior_items":len(prior),"n_selected":len(final),"empty_slots":int(empty_slots),"score_slots":cfg["score_slots"],"final_limit":cfg["final_limit"],"diversity_fill_reachable":bool(cfg["score_slots"]<cfg["final_limit"]),"early_stop_quartets":diag.get("quartets"),"raw_roots_retained":budget.raw_roots,"systems_solved":budget.system_solves,"refinements":budget.refinements,"local_seeds":budget.local_seeds})
 outputs=[]
 before_middle_outputs=[]
 if cfg.get('record_before_middle',False):
  for rank,item in enumerate(before_middle,1):
   q=item['q']
   before_middle_outputs.append({'rank':rank,'candidate_id':hashlib.sha1(np.ascontiguousarray(q).view(np.uint8)).hexdigest()[:16],'rvec':q[:3].tolist(),'tvec':q[3:6].tolist(),'axis':'z','theta1_deg':float(np.degrees(q[6])),'theta2_deg':float(np.degrees(q[7])),'source':item['source'],'observation_support':item['match'].vertices.correct_count+item['match'].centers.correct_count,'point_cost':item['cost']})
  diag['before_middle_candidates']=before_middle_outputs
 for rank,item in enumerate(final,1):
  q=item["q"]; m=item["match"]; raw=np.ascontiguousarray(q).view(np.uint8)
  outputs.append({"rank":rank,"candidate_id":hashlib.sha1(raw).hexdigest()[:16],"rvec":q[:3].tolist(),"tvec":q[3:6].tolist(),"axis":"z","theta1_deg":float(np.degrees(q[6])),"theta2_deg":float(np.degrees(q[7])),"source":item["source"],"observation_support":m.vertices.correct_count+m.centers.correct_count,"point_cost":item["cost"],"proposal_stage":item["source"],"function_evaluations":item["nfev"]})
 evidence=sum(x["source"]!="global_prior" for x in final)
 status="UNOBSERVED" if len(vr)+len(cr)==0 else ("UNDERCONSTRAINED" if len(vr)<4 or not len(cr) else "OK")
 return {"candidates":outputs,"observed_point_count":len(vr)+len(cr),"evidence_candidate_count":evidence,"prior_only_count":len(outputs)-evidence,"candidate_limit":cfg["final_limit"],"empty_slots":empty_slots,"status":status,"timings":{"initial_ms":initial_ms,"refine_ms":refine_ms,"local_ms":local_ms,"fill_select_ms":fill_ms,"total_ms":1000*(time.perf_counter()-started)},"work_counts":asdict(budget),"profile":dict(_PROFILE),"input_truncated":{"vertices":vt,"centers":ct},"generation":diag}
