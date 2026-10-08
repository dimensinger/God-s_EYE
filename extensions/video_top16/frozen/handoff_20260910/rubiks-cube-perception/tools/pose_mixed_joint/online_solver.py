"""Isolated experimental frame adapter; does not replace the default pipeline."""
import time
import numpy as np
from .bounded_generation import generate
from .portfolio import unique,legacy_key,robust_rank,spread,weak_proposals
from tools.top64_uniform_error.solver import solve_observation
from tools.pose_joint_error.run_p3_baseline import sub_observation,candidate_rank,geometry_duplicate

VARIANTS=('M','R5','R8','R12','U_select','U_proposals')

def solve_frame(record,legacy_config,variant='M',baseline_call=None):
    if variant not in VARIANTS: raise ValueError('Unsupported frozen variant')
    call=baseline_call or solve_observation;started=time.perf_counter()
    budget=dict(systems=192,proposals=512,full_checks=128);initial=budget.copy()
    candidates=[];runs=[];total_points=0
    for ri,box in enumerate(record.get('observed_rois',[])):
        sub=sub_observation(record,box);nv=len(sub['vertices_xy']);nc=len(sub['centers_xy'])
        total_points+=nv+nc
        if nv+nc==0:
            runs.append(dict(roi_index=ri,route='empty_observation',candidate_count=0));continue
        blocked=nv<4 or nc<1
        new=generate(sub,budget) if blocked else dict(candidates=[],checked_pool=[],work_counts={})
        if new['candidates']: base=new['candidates'];route='mixed_entry'
        else:
            base=call(sub,legacy_config)['candidates'];route='legacy_fallback' if blocked else 'legacy_unchanged'
        pool=unique(base+sorted(new['checked_pool'],key=legacy_key));extra=0
        if variant.startswith('R') and budget['full_checks']:
            limit=min(32,budget['full_checks']);chosen,extra=robust_rank(pool[:limit],sub,float(variant[1:]))
        elif variant=='U_select': chosen=spread(pool,np.asarray(sub['K']),protected=base)
        elif variant=='U_proposals' and budget['full_checks']:
            children,work=weak_proposals(base,sub,min(24,budget['full_checks']))
            extra=work['full_checks'];chosen=spread(pool+children,np.asarray(sub['K']),protected=base)
        else: chosen=base
        budget['full_checks']-=extra;assert min(budget.values())>=0
        runs.append(dict(roi_index=ri,route=route,candidate_count=len(chosen),new_work=new['work_counts'],
                         enhancement_full_checks=extra))
        candidates.extend({**c,'_roi_index':ri} for c in chosen)
    if len(record.get('observed_rois',[]))<=1:
        final=candidates[:16]
    else:
        # Legacy cross-ROI ranking is retained; robust costs are not calibrated across ROIs.
        final=[];K=np.asarray(record['K'],float)
        for c in sorted(candidates,key=candidate_rank):
            if not geometry_duplicate(c,final,K): final.append(c)
            if len(final)==16: break
    for i,c in enumerate(final,1): c['rank']=i;c.pop('_roi_index',None)
    return dict(frame_key=record.get('frame_key'),candidates=final,empty_slots=16-len(final),
        observed_point_count=total_points,status='EXPERIMENTAL' if total_points else 'UNOBSERVED',
        roi_runs=runs,new_work_counts={k:initial[k]-budget[k] for k in initial},
        timings=dict(total_ms=1000*(time.perf_counter()-started)),
        multi_roi_ranking='legacy support/cost; no new cross-ROI calibration')
