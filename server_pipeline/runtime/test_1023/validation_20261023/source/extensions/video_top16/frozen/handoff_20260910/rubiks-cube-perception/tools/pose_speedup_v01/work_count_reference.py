"""R_work: remove only the local wall-clock cutoff, retain four-task limit."""
from contextlib import contextmanager
import math
from tools.top64_uniform_error import solver

_ORIGINAL_SWEEP = solver._middle_angle_sweep

def count_limited_sweep(parents, v, c, K, geometry, config, started):
    limit = int(config.get('middle_angle_sweep_limit', 4))
    if limit < 0 or limit > 4:
        raise ValueError('R_work preserves the existing maximum of four tasks')
    settings = dict(config)
    # Only the inner algorithm's 8ms cutoff is removed. The task cap stays.
    # Infinity is local to this call; persisted configuration uses an explicit mode.
    settings['middle_angle_sweep_budget_ms'] = math.inf
    result, details = _ORIGINAL_SWEEP(parents, v, c, K, geometry, settings, started)
    if details.get('attempted', 0) > limit:
        raise RuntimeError('Local count limit exceeded')
    return result, details

@contextmanager
def enabled():
    previous = solver._middle_angle_sweep
    solver._middle_angle_sweep = count_limited_sweep
    try:
        yield
    finally:
        solver._middle_angle_sweep = previous
