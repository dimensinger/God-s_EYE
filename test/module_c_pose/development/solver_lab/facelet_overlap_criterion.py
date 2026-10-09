"""仅供验收的 facelet 投影 IoU；真值与身份不进入待测求解器。"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import itertools
from pathlib import Path
import sys

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[4]))
from core.shared import (BASE_POSITIONS, facelet_positions_with_morphology,
                         facelet_uv_axes_with_morphology, facelet_outward_normals_with_morphology)
from cube_pnp_noisy_candidates import project_with_jacobian


@dataclass(frozen=True)
class OverlapConfig:
    threshold: float = .70
    max_incidence_deg: float = 80.
    half_side: float = .5  # 完整子块表面；不是颜色采样时缩边的0.45 ROI
    min_visible_fraction: float = .5
    null_motion_px: float = 1e-4


def facelet_geometry(parameters, K, half_side=.5):
    """复用核心魔方模型，投影全部54片的四边形和真实外法向。"""
    theta = np.rad2deg(parameters[6:8])
    centers = facelet_positions_with_morphology('z', *theta)
    uv = facelet_uv_axes_with_morphology('z', *theta)
    normals = facelet_outward_normals_with_morphology('z', *theta)
    signs = np.array([[1, 1], [-1, 1], [-1, -1], [1, -1]])
    vertices = centers[:, None, :] + half_side * np.einsum('vi,fij->fvj', signs, uv)
    R = cv2.Rodrigues(parameters[:3])[0]
    camera_centers = centers @ R.T + parameters[3:6]
    camera_uv = uv @ R.T
    camera_normals = normals @ R.T
    facing = -np.sum(camera_normals * camera_centers, axis=1) / np.linalg.norm(camera_centers, axis=1)
    polygons = cv2.projectPoints(vertices.reshape(-1, 3), parameters[:3], parameters[3:6], K, None)[0].reshape(54, 4, 2)
    return dict(polygons=polygons, facing=facing, centers=camera_centers, uv=camera_uv,
                normals=camera_normals, depths=(vertices @ R.T + parameters[3:6])[:, :, 2])


def visible_fractions(geometry, grid=5):
    """5×5子块表面射线采样，按核心模型54个完整表面估计自遮挡比例。

    不含手遮挡、圆角及转层露出的内部塑料；这里只用于固定GT验收集合。
    """
    centers, uv, normals = (geometry[k] for k in ('centers', 'uv', 'normals'))
    xy = np.array(list(itertools.product(np.linspace(-.4, .4, grid), repeat=2)))
    samples = centers[:, None, :] + np.einsum('si,fij->fsj', xy, uv)
    rays = samples.reshape(-1, 3)
    denominator = rays @ normals.T
    numerator = np.sum(centers * normals, axis=1)
    t = np.divide(numerator, denominator, out=np.full_like(denominator, np.inf),
                  where=abs(denominator) > 1e-10)
    possible = (t > 0) & (t < 1-1e-7)
    # 避免无穷交点产生警告；不满足深度条件的平面不会参与遮挡。
    intersections = rays[:, None, :] * np.where(possible, t, 0)[:, :, None]
    offset = intersections - centers
    coords = np.einsum('rfj,fij->rfi', offset, uv)
    blocked = np.any(possible & np.all(abs(coords) <= .5+1e-8, axis=2), axis=1)
    return 1 - blocked.reshape(54, -1).mean(axis=1)


@lru_cache(maxsize=1)
def cube_facelet_permutations():
    """24个整体proper cube rotations，数组perm[g]为GT编号g对应的候选编号。

    只重标记，不旋转/重新拟合候选。对闭合与非闭合状态采用同一规则。
    """
    result = []
    for order in itertools.permutations(range(3)):
        for signs in itertools.product((-1, 1), repeat=3):
            Q = np.eye(3)[list(order)] * np.array(signs)[:, None]
            if np.linalg.det(Q) < .5:
                continue
            transformed = BASE_POSITIONS @ Q.T
            distances = np.linalg.norm(transformed[:, None] - BASE_POSITIONS[None], axis=2)
            perm = np.argmin(distances, axis=1)
            if np.max(distances[np.arange(54), perm]) > 1e-9:
                raise ValueError('facelet整体旋转映射失败')
            result.append(perm)
    return np.array(result)


def polygon_overlap(a, b):
    """返回IoU、真值覆盖率；b为真值。使用真实凸多边形，不用包围盒代替。"""
    origin = (np.mean(a, axis=0) + np.mean(b, axis=0))/2
    a = np.asarray(a-origin, np.float64)
    b = np.asarray(b-origin, np.float64)
    def signed_area(p):
        return .5 * np.sum(p[:, 0]*np.roll(p[:, 1], -1)-p[:, 1]*np.roll(p[:, 0], -1))
    area_a, area_b = abs(signed_area(a)), abs(signed_area(b))
    if min(area_a, area_b) < 1e-10:
        return 0., 0.
    if np.array_equal(a, b):
        return 1., 1.
    # float64 Sutherland-Hodgman。OpenCV float32求交曾把斜四边形自身IoU算成0.348。
    polygon = a
    orientation = 1. if signed_area(b) > 0 else -1.
    epsilon = 1e-12 * max(1., area_a, area_b)
    for start, end in zip(b, np.roll(b, -1, axis=0)):
        if not len(polygon):
            break
        edge = end-start
        delta = polygon-start
        distances = orientation*(edge[0]*delta[:, 1]-edge[1]*delta[:, 0])
        inside = distances >= -epsilon
        clipped = []
        for i in range(len(polygon)):
            previous = i-1
            if inside[previous] != inside[i]:
                fraction = distances[previous]/(distances[previous]-distances[i])
                clipped.append(polygon[previous]+fraction*(polygon[i]-polygon[previous]))
            if inside[i]:
                clipped.append(polygon[i])
        polygon = np.asarray(clipped, dtype=float).reshape(-1, 2)
    intersection = abs(signed_area(polygon)) if len(polygon) >= 3 else 0.
    intersection = max(0., min(intersection, area_a, area_b))
    return intersection / (area_a+area_b-intersection), intersection/area_b


class FaceletOverlapCriterion:
    """GT决定可验收集合，所有候选共享；不允许用候选的弱约束声明逃避扣分。"""
    def __init__(self, parameters, assignment, center_index, K, config=OverlapConfig()):
        parameters = np.asarray(parameters, dtype=float)
        self.K, self.config = K, config
        self.geometry = facelet_geometry(parameters, K, config.half_side)
        _, jac = project_with_jacobian(parameters, assignment, K, center_index)
        scale = np.array([1., 1., 1., 3., 3., 3., 1., 1.])
        _, singular, vt = np.linalg.svd(jac * scale, full_matrices=True)
        rank = int(np.sum(singular > max(1e-6, singular[0]*1e-8)))
        null = scale[:, None] * vt[rank:].T
        null_motion = np.zeros(54)
        if null.shape[1]:
            derivatives = np.stack([
                (facelet_geometry(parameters+delta, K, config.half_side)['polygons'] -
                 facelet_geometry(parameters-delta, K, config.half_side)['polygons']) / 2e-6
                for delta in np.eye(8)*1e-6], axis=-1).reshape(54, 8, 8)
            null_motion = np.linalg.norm(derivatives @ null, axis=(1, 2))
        # 雅可比在奇异姿态的零方向未必是真正的连续自由度（可能有二阶约束）。
        # 排除只使用已知精确自由度：缺层角，以及无离轴锚时的整体绕z规范变换。
        structural_states = []
        for layer, parameter in ((True, 6), (False, 7)):
            if not any((j < 4) == layer for j in assignment):
                changed = parameters.copy(); changed[parameter] += .1
                structural_states.append(changed)
        if center_index not in (2, 3, 4, 5):
            changed = parameters.copy()
            rz = cv2.Rodrigues(np.array([0., 0., .1]))[0]
            changed[:3] = cv2.Rodrigues(cv2.Rodrigues(parameters[:3])[0] @ rz)[0].ravel()
            changed[6] += .1; changed[7] -= .1
            structural_states.append(changed)
        structural_motion = np.zeros(54)
        observed = project_with_jacobian(parameters, assignment, K, center_index)[0]
        for changed in structural_states:
            if np.max(abs(project_with_jacobian(changed, assignment, K, center_index)[0]-observed)) > 1e-7:
                raise AssertionError('用于排除facelet的自由度不是观测的精确不变量')
            moved = facelet_geometry(changed, K, config.half_side)['polygons']
            structural_motion = np.maximum(structural_motion,
                np.linalg.norm(moved-self.geometry['polygons'], axis=(1, 2)))
        facing = self.geometry['facing']
        self.visibility = visible_fractions(self.geometry)
        self.reasons = []
        for i in range(54):
            if np.min(self.geometry['depths'][i]) <= 0 or facing[i] <= 0:
                reason = 'backface_or_behind_camera'
            elif facing[i] < np.cos(np.deg2rad(config.max_incidence_deg)):
                reason = 'grazing'
            elif self.visibility[i] < config.min_visible_fraction:
                reason = 'mostly_self_occluded'
            elif structural_motion[i] > config.null_motion_px:
                reason = 'unconstrained_projection'
            else:
                reason = 'eligible'
            self.reasons.append(reason)
        self.eligible = np.flatnonzero(np.array(self.reasons) == 'eligible')
        self.null_motion = null_motion
        self.structural_motion = structural_motion
        self.rank = rank

    def metadata(self):
        return dict(eligible_ids=self.eligible.tolist(), eligible_count=len(self.eligible),
                    observation_rank=self.rank, exclusions={reason: [i for i, r in enumerate(self.reasons) if r == reason]
                    for reason in sorted(set(self.reasons)) if reason != 'eligible'},
                    null_motion_px=self.null_motion.tolist(), structural_motion_px=self.structural_motion.tolist(),
                    visible_fraction=self.visibility.tolist())

    def evaluate(self, parameters):
        if not len(self.eligible):
            return dict(passed=False, status='not_evaluable', min_iou=None,
                        mean_iou=None, fraction_above_threshold=None, ious=[], permutation=None)
        estimate = facelet_geometry(parameters, self.K, self.config.half_side)
        truth = self.geometry['polygons'][self.eligible]
        pred = estimate['polygons']
        overlaps = np.zeros((54, len(truth)))
        coverages = np.zeros_like(overlaps)
        aabb = np.all(pred.min(axis=1)[:, None] < truth.max(axis=1)[None], axis=2)
        aabb &= np.all(pred.max(axis=1)[:, None] > truth.min(axis=1)[None], axis=2)
        aabb &= (estimate['facing'] > 0)[:, None]
        aabb &= np.all(estimate['depths'] > 0, axis=1)[:, None]
        for p, g in np.argwhere(aabb):
            overlaps[p, g], coverages[p, g] = polygon_overlap(pred[p], truth[g])
        perms = cube_facelet_permutations()
        values = overlaps[perms[:, self.eligible], np.arange(len(truth))]
        # 先最大化最差片的IoU；均值仅用于最差片相同时的排序。
        best = max(range(len(perms)), key=lambda j: (float(values[j].min()), float(values[j].mean())))
        ious = values[best]
        return dict(passed=bool(np.all(ious > self.config.threshold)), status='evaluated',
                    min_iou=float(ious.min()), mean_iou=float(ious.mean()),
                    fraction_above_threshold=float(np.mean(ious > self.config.threshold)),
                    ious=ious.tolist(), permutation=perms[best].tolist(),
                    gt_coverages=coverages[perms[best, self.eligible], np.arange(len(truth))].tolist())
