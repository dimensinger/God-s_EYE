"""Actual observation-only full-pipeline calls for named speed-study variants."""
from contextlib import ExitStack
import time
from . import stable_reference, work_count_reference, analytic_refine
from tools.a192_pose_iou_validation.candidate_visibility import _cached
from tools.top64_uniform_error.solver import solve_observation

VARIANTS = ('R_stable','R_work','V_J')

def invoke(record, config, variant):
    if variant not in VARIANTS:
        raise ValueError('Unknown experiment variant')
    baseline_details=[]
    def actual_baseline(sub, cfg):
        value=solve_observation(sub, cfg)
        baseline_details.append(dict(timings=value.get('timings',{}),
            work=value.get('work_counts',{}), generation=value.get('generation',{}),
            profile=value.get('profile',{})))
        return value
    _cached.cache_clear()
    started=time.perf_counter()
    with ExitStack() as stack:
        if variant in ('R_work','V_J'):
            stack.enter_context(work_count_reference.enabled())
        if variant=='V_J':
            stack.enter_context(analytic_refine.enabled())
        prediction=stable_reference.solve_frame(record,config,baseline_call=actual_baseline)
    elapsed_ms=1000.*(time.perf_counter()-started)
    prediction['variant']=variant
    prediction['frame_key']=record['frame_key']
    return dict(prediction=prediction,elapsed_ms=elapsed_ms,
        actual_baseline_calls=len(baseline_details),baseline_details=baseline_details,
        visibility_cache=_cached.cache_info()._asdict(),cached_baseline=False)
