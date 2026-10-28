"""Original Top1 full effective observation strict5 plus original unwrapped physical guard."""
import json,time,hashlib
from pathlib import Path
RULE=dict(name='top1_full5_physical_only',point_scope='all_effective_query_points',epsilon_roi_px=5,rank=1,cost_or_ambiguity_rejection=False)
def verify():
 lock=json.loads(Path(__file__).with_name('POLICY_LOCK.json').read_text());assert lock['rule']==RULE
 for p,h in lock['policy_source_files'].items():assert hashlib.sha256(Path(__file__).with_name(p).read_bytes()).hexdigest()==h,p
 return lock

def build_from_existing_runtime():
 verify()
 from refine_visible_trial import assignments_batch
 from refine_matching import MatchingContext
 from refine_exact import physical_guard
 return dict(assign=assignments_batch,context=MatchingContext,guard=physical_guard)

def binding(prediction):
 return [(tuple(c['q']),tuple(c.get('retained_observation_indices',[])),c.get('source'),c.get('parent_index'))for c in prediction['candidates']]

def evaluate(ex,query,prediction):
 import numpy as np
 started=time.perf_counter();before=binding(prediction);cs=prediction['candidates'];assert len(cs)<=16;strict=False;physical=False;count=len(query['points'])
 if cs:
  q=np.asarray(cs[0]['q'],float);assert q.shape==(8,) and np.isfinite(q).all()
  points=query['points'];xy=np.asarray([p.get('xy',p.get('xy_roi'))for p in points],float).reshape(-1,2);types=np.asarray([p['type']=='center'for p in points],int);K=np.asarray(query['H_full_to_roi'],float)@np.asarray(query['K'],float)
  ctx=ex['context'](xy,types);status=ex['assign']([q],[xy],[types],K,contexts=[ctx])[0]
  strict=bool(status['strict']);physical=bool(ex['guard'](q))
 allowed=strict and physical;assert before==binding(prediction);elapsed=(time.perf_counter()-started)*1000
 return dict(rule=RULE,action='single'if allowed else'reject',reliable=allowed,full_strict5=strict,physical_guard=physical,point_count=count,point_ids=list(range(count)),feature_ms=elapsed,total_ms=elapsed,coordinate_space='canonical_raw_q',candidate_count=len(cs),candidate_binding_sha256=hashlib.sha256(repr(before).encode()).hexdigest(),first_candidate_unchanged=True)

def install_host():
 verify()
 import core.module_c_pose.top16_solver as solver
 original=solver.assess_pose
 def assess_pose(prediction,diagnostics,**kwargs):
  prior=original(prediction,diagnostics,**kwargs);record=prediction['full5_acceptance'];assert record['rule']==RULE and record['candidate_count']==len(prediction['candidates']) and record['first_candidate_unchanged'];allowed=record['full_strict5']and record['physical_guard'];assert record['reliable']==allowed
  out=dict(prior);out.update(reliable=allowed,reason=''if allowed else'not_top1_full5_physical',acceptance_policy=RULE['name'],acceptance_action=record['action'],rule=RULE,feature_ms=record['feature_ms'],policy_total_ms=record['total_ms'],full_strict5=record['full_strict5'],physical_guard=record['physical_guard'],prior_old_rule=prior);return out
 solver.assess_pose=assess_pose
