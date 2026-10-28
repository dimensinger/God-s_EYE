"""Pure online-only final observation normalization, no GT or model access."""
import numpy as np

def restore_if_complete(candidate, uv, visible, full_context):
    if candidate['excluded_observation_index'] is None:
        return candidate, dict(checked=False, restored=False)
    slots, groups = full_context.minimum_cost(uv, visible)
    if slots is None:
        return candidate, dict(checked=True, restored=False, reason='typed_cardinality')
    feasible = full_context.strict(uv, visible, groups=groups)
    if feasible is None:
        return candidate, dict(checked=True, restored=False, reason='no_full_5px_assignment')
    residual = uv[slots] - full_context.xy
    strict_residual = uv[feasible] - full_context.xy
    result = dict(candidate)
    result.update(generation_excluded_observation_index=candidate['excluded_observation_index'],
                  generation_retained_observation_indices=list(candidate['retained_observation_indices']),
                  excluded_observation_index=None,
                  retained_observation_indices=list(range(len(full_context.xy))),
                  observation_cost=float((residual * residual).mean()),
                  max_point_error_px=float(np.linalg.norm(strict_residual, axis=1).max()),
                  strict_all_observed_5px=True)
    return result, dict(checked=True, restored=True,
                       minimum_cost_assignment=slots.tolist(),
                       feasible_5px_assignment=feasible.tolist(),
                       assignments_differ=not np.array_equal(slots, feasible),
                       minimum_cost_maxerror=float(np.linalg.norm(residual, axis=1).max()))

def original_sort_key(candidate):
    return (candidate['excluded_observation_index'] is not None,
            candidate['observation_cost'], candidate['parent_index'], candidate['source'])
