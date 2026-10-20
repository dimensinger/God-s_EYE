"""GT-free local-region learned refinement pipeline.
Only strict all-observation physically valid outputs are public candidates.
This module deliberately has no imports of training or white/GT evaluators.
"""
import json,time,sys
from pathlib import Path
import numpy as np,torch
from model import Correction,geom,q_visible,encode,q_project
from refine import suggest_frame,physical_guard,project_jac
sys.path.insert(0,str(Path(__file__).parent/'evaluation'))
from retrieval_candidates import RetrievedCandidates,observation_arrays
class LearnedRefinementPipeline:
    def __init__(self,checkpoint=None,lm_steps=3):
        if lm_steps not in (2,3):raise ValueError('This contender permits two or three local corrections')
        start=time.perf_counter();torch.set_num_threads(1)
        checkpoint=Path(checkpoint) if checkpoint else Path(__file__).parent/'near32/best.pt';ck=torch.load(checkpoint,map_location='cpu',weights_only=False);cfg=ck['config']
        self.model=Correction(cfg['width'],cfg['hidden'],19 if cfg.get('state_context') else 13);self.model.load_state_dict(ck['model']);self.model.eval();self.retrieval=RetrievedCandidates(fast=True);self.lm_steps=lm_steps;self.checkpoint=checkpoint
        self.load_ms=(time.perf_counter()-start)*1000
    def warmup(self):
        start=time.perf_counter();q=geom.raw_to_internal(np.array([40.,40.,40.,500.,0.,0.,40.,40.]));uv=q_project(q,geom.K);visible=q_visible(q,geom.K);physical_guard(q);project_jac(q,geom.K);feature=encode(q,uv[visible],(np.arange(14)>=8)[visible].astype(int),np.ones(visible.sum()),uv,visible,geom.K)
        with torch.no_grad():self.model(*[torch.from_numpy(x[None]) for x in feature])
        return dict(load_ms=self.load_ms,warmup_ms=(time.perf_counter()-start)*1000)
    def infer(self,query):
        start=time.perf_counter()
        if tuple(query.get('image_size',(1920,1080)))!=(1920,1080):raise ValueError('This version requires calibrated1920x1080 camera')
        if len(query['points'])>64:raise ValueError('At most64 retained observations supported')
        if not all(np.isfinite(float(p['confidence'])) for p in query['points']):raise ValueError('Finite confidence required')
        initial=self.retrieval(query);after_retrieval=time.perf_counter()
        obs,types,H=observation_arrays(query);confidence=np.array([p['confidence'] for p in query['points']]);qarray=np.array([c['q'] for c in initial['candidates']],dtype=float).reshape(-1,8)
        pool,meta=suggest_frame(self.model,qarray,obs,types,confidence,H@geom.K,True,self.lm_steps)
        candidates=[]
        for c in pool:
            if not c['strict']:continue
            parent=initial['candidates'][c['parent']]
            candidates.append(dict(q=c['q'],observation_cost=c['cost'],max_point_error_px=c['maxerror'],strict_all_observed_5px=True,source=c['source'],parent_index=c['parent'],family_id=parent['family_id'],member_row=parent['member_row']))
        end=time.perf_counter();return dict(id=query['id'],skipped=initial['skipped'],candidates=candidates,returned_family_count=len(initial['retrieval']['family_ids']),input_candidate_count=len(qarray),model_calls=meta['calls'],model_accepted=meta['accepted'],timing_ms=dict(retrieval=(after_retrieval-start)*1000,refinement_and_output=(end-after_retrieval)*1000,total=(end-start)*1000),library_scope=dict(representatives=1478752,families=65469,full8695003=False))
