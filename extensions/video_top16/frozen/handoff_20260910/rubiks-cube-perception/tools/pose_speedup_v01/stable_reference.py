"""S0: isolate invalid candidates without editing the frozen inference files."""
from contextlib import contextmanager
from types import FunctionType
import time
import numpy as np
from tools.pose_mixed_joint import online_supplement, mixed_initializers, candidate_helpers
from tools.pose_mixed_joint import plateau_retention
from tools.pose_mixed_joint.balanced_task_order import balanced_order
from .surface_guard import SurfaceGuard

@contextmanager
def filtered_initial_selection(guard):
    modules = (mixed_initializers, candidate_helpers)
    originals = [m._select_bounded_diverse_impl for m in modules]
    def wrap(original):
        def select(items, *args, **kwargs):
            return original(guard.filter(items, 'initial_selection'), *args, **kwargs)
        return select
    try:
        for module, original in zip(modules, originals):
            module._select_bounded_diverse_impl = wrap(original)
        yield
    finally:
        for module, original in zip(modules, originals):
            module._select_bounded_diverse_impl = original

def solve_frame(record, legacy_config, baseline_call=None):
    started = time.perf_counter()
    guard = SurfaceGuard()
    def generate(sub, budget):
        if len(sub['vertices_xy']) < 4 and len(sub['centers_xy']) > 0:
            with balanced_order():
                result = online_supplement.generate(sub, budget)
        else:
            result = online_supplement.generate(sub, budget)
        result = dict(result)
        for key in ('candidates', 'checked_pool'):
            result[key] = guard.filter(result.get(key, []), 'generated_' + key)
        return result

    def spread(candidates, K, protected=()):
        return plateau_retention.spread(guard.filter(candidates, 'shape_selection'), K,
                                      protected=guard.filter(protected, 'protected'))

    def weak(candidates, sub, budget=24):
        children, counts = online_supplement.weak_proposals(
            guard.filter(candidates, 'weak_parents'), sub, budget)
        return guard.filter(children, 'weak_children'), counts

    raw_call = baseline_call or online_supplement.solve_observation
    def checked_baseline(sub, cfg):
        result = dict(raw_call(sub, cfg))
        result['candidates'] = guard.filter(result['candidates'], 'baseline_return')
        return result

    namespace = dict(online_supplement.solve_frame.__globals__)
    namespace.update(generate=generate, spread=spread, weak_proposals=weak)
    implementation = FunctionType(online_supplement.solve_frame.__code__, namespace,
        's0_observed_frame', online_supplement.solve_frame.__defaults__)
    with filtered_initial_selection(guard):
        result = implementation(record, legacy_config, variant='M_supplement_U',
                                baseline_call=checked_baseline)
    result['candidates'] = [{**c, 'rank':i + 1} for i, c in enumerate(
        guard.filter(result['candidates'], 'final_output'))]
    result['empty_slots'] = 16 - len(result['candidates'])
    result['variant'] = 'R_stable_v01'
    result['surface_audit'] = guard.report()
    result['timings']['total_ms'] = 1000.0 * (time.perf_counter() - started)
    result['threading_contract'] = 'sequential calls per process'
    result['default_replaced'] = False
    return result
