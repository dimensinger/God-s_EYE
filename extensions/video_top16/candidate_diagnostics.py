"""候选的结构性约束检查与近似解释分组；不改变求解评分或排序。"""
from dataclasses import dataclass, asdict
import numpy as np
from scipy.optimize import linear_sum_assignment


@dataclass(frozen=True)
class GroupThresholds:
    # 初始诊断阈值，需用人工审核数据校准，不是正确性认证阈值。
    axis_degrees: float = 12.0
    translation_cube_sides: float = 0.10
    shape_rms_cube_sides: float = 0.12
    near_zero_degrees: float = 7.5
    whole_shape_rms_cube_sides: float = 0.12


def describe(candidate, slots, model_points, base_points, rotation):
    """slots 是真实一对一匹配结果；未匹配检测不计入层约束。"""
    axis_id = {'x': 0, 'y': 1, 'z': 2}[candidate['axis']]
    base = np.asarray(base_points, float)
    slots = np.asarray(slots, int)
    corner_ids = slots[(slots >= 0) & (slots < 8)]
    groups = [np.flatnonzero(base[:8, axis_id] > 0),
              np.flatnonzero(base[:8, axis_id] < 0)]
    support = [np.flatnonzero(np.isin(slots, ids)).tolist() for ids in groups]
    centers = slots[slots >= 8]
    off_axis = [int(s) for s in centers if np.linalg.norm(
        np.delete(base[s], axis_id)) > 1e-8]
    camera = np.asarray(model_points) @ rotation.T + np.asarray(candidate['tvec'])
    return dict(rank=candidate['rank'], cost=float(candidate['observation_cost']),
                layer_angles_degrees=[candidate.get('theta1_deg'), candidate.get('theta2_deg')],
                axis=rotation[:, axis_id].tolist(), translation=list(candidate['tvec']),
                layer_support_observations=support,
                corner_count_per_layer=[len(x) for x in support],
                free_layer_angles=[not bool(x) for x in support],
                off_axis_center_count=len(off_axis),
                absolute_layer_angles_anchored=bool(off_axis),
                relative_layer_rotation_supported=all(bool(x) for x in support),
                matched_observations=np.flatnonzero(slots >= 0).tolist(),
                layer_corners=[camera[ids].tolist() for ids in groups],
                centers=camera[8:].tolist(),
                notes=['Structural support is necessary, not proof of accurate angles.',
                       'Free angle means absent from matched-point geometry; visibility can still constrain it.'])


def set_rms(a, b):
    """匿名几何点集的一对一距离，自动消除点编号置换。"""
    d = np.linalg.norm(np.asarray(a)[:, None] - np.asarray(b)[None], axis=2)
    i, j = linear_sum_assignment(d ** 2)
    return float(np.sqrt(np.mean(d[i, j] ** 2)) / 3.0)


def compare(a, b, thresholds=GroupThresholds()):
    """忽略无支撑层形状；轴翻转时交换两层；保守比较匹配观测归属。"""
    dot = float(np.clip(np.dot(a['axis'], b['axis']), -1, 1))
    order = [0, 1] if dot >= 0 else [1, 0]
    angle = float(np.degrees(np.arccos(abs(dot))))
    translation = float(np.linalg.norm(np.asarray(a['translation']) - b['translation']) / 3)
    # 近零转角时，转轴与分层编号不代表不同的当前形状。
    # 比较完整角点和中心，避免只因局部投影相近而合并不同重建。
    angles = a.get('layer_angles_degrees', []) + b.get('layer_angles_degrees', [])
    near_zero = (len(angles) == 4 and all(x is not None and
                 abs(x) <= thresholds.near_zero_degrees for x in angles))
    whole_shape = max(set_rms(np.concatenate(a['layer_corners']),
                              np.concatenate(b['layer_corners'])),
                      set_rms(a['centers'], b['centers']))
    if (near_zero and a['matched_observations'] == b['matched_observations'] and
            whole_shape <= thresholds.whole_shape_rms_cube_sides):
        return dict(same_explanation=True, equivalence_reason='near_zero_whole_shape',
                    axis_degrees=angle, translation_cube_sides=translation,
                    whole_shape_rms_cube_sides=whole_shape)
    same_support = (a['matched_observations'] == b['matched_observations'] and
                    all(a['layer_support_observations'][i] == b['layer_support_observations'][j]
                        for i, j in enumerate(order)))
    distances = [set_rms(a['layer_corners'][i], b['layer_corners'][j])
                 for i, j in enumerate(order) if a['layer_support_observations'][i]]
    # 有离轴中心时，中层参考朝向也必须相近；无离轴中心不强制它。
    if a['off_axis_center_count'] or b['off_axis_center_count']:
        distances.append(set_rms(a['centers'], b['centers']))
    shape = max(distances, default=float('inf'))
    same = (same_support and angle <= thresholds.axis_degrees and
            translation <= thresholds.translation_cube_sides and
            shape <= thresholds.shape_rms_cube_sides)
    return dict(same_explanation=bool(same), same_support=bool(same_support),
                axis_degrees=angle, translation_cube_sides=translation,
                shape_rms_cube_sides=shape)


def group_candidates(descriptions, thresholds=GroupThresholds()):
    """近零形状以组的最低cost候选为固定锚点；其他情况用完整链接。"""
    groups = []
    for a in sorted(descriptions, key=lambda x: (x['cost'], x['rank'])):
        for group in groups:
            anchor = compare(a, group[0], thresholds)
            if (anchor.get('equivalence_reason') == 'near_zero_whole_shape' or
                    all(compare(a, b, thresholds)['same_explanation'] for b in group)):
                group.append(a)
                break
        else:
            groups.append([a])
    return dict(thresholds=asdict(thresholds),
                groups=[dict(ranks=[a['rank'] for a in g], representative_rank=g[0]['rank'],
                             best_cost=g[0]['cost']) for g in groups],
                candidates=descriptions,
                interpretation='Approximate observed-explanation grouping, not physical identity certification.')


def group_layer_count_view_angle(descriptions, angle_tolerance=12.0,
                                thresholds=GroupThresholds()):
    """按可限制层数和视线锐角分组；近零相同完整形状可越过这两项限制。"""
    groups = []
    for a in sorted(descriptions, key=lambda x: (x['cost'], x['rank'])):
        axis, view = np.asarray(a['axis']), np.asarray(a['translation'])
        cosine = abs(np.dot(axis, view)) / (np.linalg.norm(axis) * np.linalg.norm(view))
        a['axis_view_angle_deg'] = float(np.degrees(np.arccos(np.clip(cosine, 0, 1))))
        a['constrainable_layer_count'] = (sum(n > 0 for n in a['corner_count_per_layer'])
                                         + int(a['off_axis_center_count'] > 0))
        for group in groups:
            near_zero = compare(a, group[0], thresholds).get('equivalence_reason') == 'near_zero_whole_shape'
            angles = [b['axis_view_angle_deg'] for b in group] + [a['axis_view_angle_deg']]
            regular = (all(b['constrainable_layer_count'] == a['constrainable_layer_count']
                           for b in group) and max(angles) - min(angles) <= angle_tolerance)
            if near_zero or regular:
                group.append(a)
                break
        else:
            groups.append([a])
    return dict(groups=[dict(ranks=[a['rank'] for a in g],
                             representative_rank=g[0]['rank'], best_cost=g[0]['cost'],
                             constrainable_layer_counts=sorted({a['constrainable_layer_count'] for a in g}),
                             angle_min=min(a['axis_view_angle_deg'] for a in g),
                             angle_max=max(a['axis_view_angle_deg'] for a in g)) for g in groups],
                candidates=descriptions, angle_tolerance_degrees=angle_tolerance,
                thresholds=asdict(thresholds))
