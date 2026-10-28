"""Experimental dev-validated wrapper; preserves frozen baseline module unchanged.
Online imports never include ground-truth or white-model evaluation modules.
"""
import time,json
import numpy as np
from rescue import AlignmentRescue,BASE,observation_arrays
from pipeline import LearnedRefinementPipeline
from refine import suggest_frame
from model import geom
CONFIGS={
 'compact':dict(neighbors=4,max_triangles=16,prefit=32,per_type=1),
 'balanced':dict(neighbors=8,max_triangles=16,prefit=32,per_type=2,prune_counts=True),
 'v1':dict(neighbors=8,max_triangles=24,prefit=64,per_type=2),
 'wider':dict(neighbors=32,max_triangles=48,prefit=192,per_type=2)}
# Frozen values derived offline using train1024 only; no runtime GT file access.
SCALE_BOUNDS=(.4,1.3);SHIFT_BOUND=50.;FIT_ERROR=20.
class RescuedPipeline:
 def __init__(self,variant='balanced',base=None):
  if variant not in CONFIGS:raise ValueError('Unknown bounded configuration')
  start=time.perf_counter();self.base=base if base is not None else LearnedRefinementPipeline();self.rescue=AlignmentRescue(self.base.retrieval,**CONFIGS[variant],scale_bounds=SCALE_BOUNDS,shift_bound=SHIFT_BOUND,fit_error=FIT_ERROR);self.variant=variant;self.load_ms=(time.perf_counter()-start)*1000
 def warmup(self):return self.base.warmup()
 def infer(self,query):
  start=time.perf_counter()
  if tuple(query.get('image_size',(1920,1080)))!=(1920,1080):raise ValueError('Requires calibrated1920x1080 camera')
  if len(query['points'])>64:raise ValueError('At most64 retained observations supported')
  if not all(np.isfinite(float(p['confidence'])) for p in query['points']):raise ValueError('Finite confidence required')
  initial=self.base.retrieval(query);t1=time.perf_counter();retrieved=self.rescue(query,initial);t2=time.perf_counter()
  obs,types,H=observation_arrays(query);confidence=np.array([p['confidence'] for p in query['points']]);qs=np.array([c['q'] for c in retrieved['candidates']],float).reshape(-1,8)
  pool,meta=suggest_frame(self.base.model,qs,obs,types,confidence,H@geom.K,True,3)
  candidates=[]
  for c in pool:
   if not c['strict']:continue
   parent=retrieved['candidates'][c['parent']]
   candidates.append(dict(q=c['q'],observation_cost=c['cost'],max_point_error_px=c['maxerror'],strict_all_observed_5px=True,source=c['source'],parent_index=c['parent'],family_id=parent['family_id'],member_row=parent['member_row']))
  output=dict(id=query['id'],skipped=initial['skipped'],candidates=candidates,original_returned_family_count=len(initial['retrieval']['family_ids']),rescue=retrieved['rescue'],input_candidate_count=len(qs),model_calls=meta['calls'],model_accepted=meta['accepted'],variant=self.variant,rescue_seed_provenance=retrieved['candidates'] if retrieved['rescue']['attempted'] else [],library_scope=dict(representatives=1478752,families=65469,reference_members=90193,full8695003=False))
  output['timing_ms']=dict(original_retrieval=(t1-start)*1000,rescue=(t2-t1)*1000,preparation_refinement_output=(time.perf_counter()-t2)*1000)
  output['timing_ms']['total']=(time.perf_counter()-start)*1000
  return output
