"""Top16可靠帧判定：高cost、低cost竞争解释，阈值来自600帧实验。"""
import math


def assess_pose(prediction, diagnostics, *, cost_limit=30., low_cost_limit=5.,
                confusion_limit=.8, tau=1.):
    candidates = prediction.get('candidates', [])
    groups = diagnostics.get('groups', [])
    first = float(candidates[0]['observation_cost']) if candidates else None
    second = float(groups[1]['best_cost']) if len(groups) > 1 else None
    confusion = (math.exp(-max(0., second-first) / tau)
                 if second is not None and first is not None
                 and math.isfinite(first) and math.isfinite(second) else 0.)
    reason = ''
    if first is None or not math.isfinite(first) or not groups:
        reason = 'no_pose_candidates'
    elif first > cost_limit:
        reason = 'pose_cost_too_large'
    elif second is not None and second <= low_cost_limit and confusion >= confusion_limit:
        reason = 'pose_explanations_ambiguous'
    return dict(reliable=not bool(reason), reason=reason, top1_cost=first,
                second_group_cost=second, confusion=confusion, group_count=len(groups),
                groups=groups, cost_limit=cost_limit, low_cost_limit=low_cost_limit,
                confusion_limit=confusion_limit, tau=tau,
                grouping=dict(layer_count=True, view_angle_span_degrees=12.,
                              near_zero_degrees=7.5, whole_shape_rms_cube_sides=.12))
