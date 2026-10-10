"""Observation-only callable supplement with lazy fallback and shared ROI budget."""
import time
import numpy as np
from .bounded_generation import generate
from .portfolio import unique,legacy_key,weak_proposals
from .portfolio_cache import spread
from tools.top64_uniform_error.solver import solve_observation
from tools.pose_joint_error.run_p3_baseline import sub_observation,candidate_rank,geometry_duplicate

def solve_frame(record,legacy_config,variant='M_supplement_U',baseline_call=None):
    if variant not in ('M_supplement','M_supplement_U'): raise ValueError('Unknown supplement variant')
    call=baseline_call or solve_observation;start=time.perf_counter()
    remaining=dict(systems=192,proposals=512,full_checks=128);initial=remaining.copy()
    output=[];components=[];runs=[];total=0
    for ri,box in enumerate(record.get('observed_rois',[])):
        sub=sub_observation(record,box);nv=len(sub['vertices_xy']);nc=len(sub['centers_xy']);total+=nv+nc
        if nv+nc==0:
            runs.append(dict(roi_index=ri,route='unobserved'));continue
        blocked=nv<4 or nc==0;old=[]
        if blocked:
            generated=generate(sub,remaining);trigger=True
            if not generated['candidates']: old=call(sub,legacy_config)['candidates']
        else:
            old=call(sub,legacy_config)['candidates']
            support=max((c['observation_support'] for c in old),default=0)
            trigger=nc>=2 and support<nv+nc
            generated=generate(sub,remaining) if trigger else dict(candidates=[],checked_pool=[],work_counts={})
        base=generated['candidates'] if blocked and generated['candidates'] else old
        pool=unique(base+sorted(generated['checked_pool'],key=legacy_key))
        if trigger and generated['candidates'] and not blocked:
            selected=spread(pool,np.asarray(sub['K']),protected=base)
        else:
            selected=base
        work=dict(full_checks=0,parents=0,proposals=0)
        if variant=='M_supplement_U':
            children,work=weak_proposals(selected,sub,min(24,remaining['full_checks']))
            remaining['full_checks']-=work['full_checks']
            chosen=spread(pool+children,np.asarray(sub['K']),protected=selected)
        else:
            chosen=selected
        components.extend({**c,'_roi_index':ri} for c in selected)
        output.extend({**c,'_roi_index':ri} for c in chosen)
        runs.append(dict(roi_index=ri,blocked=blocked,trigger=trigger,
            generation=generated['work_counts'],uncertainty=work,
            candidate_count=len(chosen),observed_points=nv+nc))
    K=np.asarray(record['K'],float)
    def merge(candidates):
        if len(runs)<=1:
            return [{k:v for k,v in c.items() if k!='_roi_index'} for c in candidates[:16]]
        kept=[]
        for candidate in sorted(candidates,key=candidate_rank):
            if not geometry_duplicate(candidate,kept,K): kept.append(candidate)
            if len(kept)==16: break
        return [{k:v for k,v in c.items() if k!='_roi_index'} for c in kept]
    chosen=merge(output)
    chosen=[{**c,'rank':i+1} for i,c in enumerate(chosen)]
    assert len(chosen)<=16 and all(v>=0 for v in remaining.values())
    return dict(candidates=chosen,empty_slots=16-len(chosen),candidate_limit=16,
        observed_point_count=total,status='EXPERIMENTAL' if chosen else 'UNOBSERVED',
        roi_runs=runs,work_counts={k:initial[k]-remaining[k] for k in remaining},
        budget_remaining=remaining,timings=dict(total_ms=1000*(time.perf_counter()-start)),
        variant=variant,default_replaced=False)
