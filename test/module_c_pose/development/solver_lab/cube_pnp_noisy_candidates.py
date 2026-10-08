"""N1 含噪无序点候选：代数/角网格初值、像素精化、层角可观测性。

研究接口返回所有通过像素容差的已发现候选，不声称全局完备。
角点恰为四个时包含跨层204轨道及同层6轨道；中心可为0或1个。
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import itertools
import math
from pathlib import Path
import sys
import time

import cv2
import numpy as np
from scipy.optimize import least_squares

sys.path.insert(0, str(Path(__file__).resolve().parents[4]))
from core.shared import CENTERS_3D, CORNERS_3D_BASE
from cube_2x2_polynomial import split_layer_angles_from_center
from cube_2x2_projective_template import default_bank, solve_projective_template_full
from cube_2x2_unknown_correspondence import assignment_orbits, build_assignment_system, d4_assignment_key
from cube_pnp_polynomial import image_bearings
from cube_pnp_prototype import _recover_pose


@dataclass
class NoisyCandidate:
    assignment: tuple[int, ...]
    center_index: int | None
    parameters: np.ndarray  # rvec, tvec, theta1/2 rad
    rms_px: float
    max_error_px: float
    observable: dict
    source: str

    @property
    def theta_deg(self):
        return np.rad2deg(self.parameters[6:8])

    @property
    def reported_theta_deg(self):
        """缺失或耦合角不对外冒充一个已测得的标量。"""
        return [float(value) if identified else None for value, identified in
                zip(self.theta_deg, self.observable['individual_identifiable'])]


def object_geometry(assignment, angles, center_index=None, *, quotient=False):
    """坐标及对层角（弧度）的解析导数。"""
    indices = np.asarray(assignment, int)
    points = CORNERS_3D_BASE[indices].copy()
    ntheta = 1 if quotient else 2
    deriv = np.zeros((len(points), 3, ntheta))
    for top in (True, False):
        selected = indices < 4 if top else indices >= 4
        axis = 0 if quotient or top else 1
        angle = 0. if quotient and top else float(angles[axis]) * (-1 if top else 1)
        c, s = math.cos(angle), math.sin(angle)
        xy = points[selected, :2].copy()
        points[selected, 0] = c * xy[:, 0] - s * xy[:, 1]
        points[selected, 1] = s * xy[:, 0] + c * xy[:, 1]
        if not (quotient and top):
            sign = -1 if top else 1
            deriv[selected, 0, axis] = -sign * points[selected, 1]
            deriv[selected, 1, axis] = sign * points[selected, 0]
    if center_index is not None:
        points = np.vstack([points, CENTERS_3D[center_index]])
        deriv = np.concatenate([deriv, np.zeros((1, 3, ntheta))])
    return points, deriv


def project_with_jacobian(parameters, assignment, K, center_index=None, *, quotient=False):
    objects, derivatives = object_geometry(assignment, parameters[6:], center_index, quotient=quotient)
    image, cvjac = cv2.projectPoints(objects, parameters[:3], parameters[3:6], K, None)
    rotation = cv2.Rodrigues(parameters[:3])[0]
    camera = objects @ rotation.T + parameters[3:6]
    z = camera[:, 2]
    dp = np.zeros((len(objects), 2, 3))
    dp[:, 0, 0] = K[0, 0] / z
    dp[:, 1, 1] = K[1, 1] / z
    dp[:, 0, 2] = -K[0, 0] * camera[:, 0] / z**2
    dp[:, 1, 2] = -K[1, 1] * camera[:, 1] / z**2
    angle_jac = np.einsum('nij,jk,nkl->nil', dp, rotation, derivatives).reshape(2 * len(objects), -1)
    return image.reshape(-1, 2), np.column_stack([cvjac[:, :6], angle_jac])


def refine(parameters, assignment, pixels, K, center_index=None, *, quotient=False, max_nfev=50,
           angle_bounds=None):
    ntheta = 1 if quotient else 2
    bound = math.pi / 2 if quotient else math.pi / 4
    lower = np.r_[[-np.inf] * 5, 3., [-bound] * ntheta]
    upper = np.r_[[np.inf] * 6, [bound] * ntheta]
    if angle_bounds is not None:
        lower[6:] = np.deg2rad(np.asarray(angle_bounds)[:, 0])
        upper[6:] = np.deg2rad(np.asarray(angle_bounds)[:, 1])
    start = np.maximum(lower + 1e-9, np.minimum(upper - 1e-9, parameters))
    # scipy 会分别请求 fun/jac，同一参数点共用一次投影。
    cached_x, cached_value = None, None

    def evaluate(x):
        nonlocal cached_x, cached_value
        if cached_x is None or not np.array_equal(x, cached_x):
            projected, jac = project_with_jacobian(x, assignment, K, center_index, quotient=quotient)
            cached_x = x.copy()
            cached_value = ((projected - pixels).ravel(), jac)
        return cached_value

    fit = least_squares(lambda x: evaluate(x)[0], start, jac=lambda x: evaluate(x)[1],
                        bounds=(lower, upper), max_nfev=max_nfev,
                        ftol=1e-8, xtol=1e-8, gtol=1e-7)
    residual = evaluate(fit.x)[0].reshape(-1, 2)
    errors = np.linalg.norm(residual, axis=1)
    return fit.x, float(np.sqrt(np.mean(errors**2))), float(np.max(errors))


def angle_observability(parameters, assignment, K, center_index, sigma_px):
    """消去整体姿态后的两层角信息；结构缺失与局部病态单独报告。"""
    _, jac = project_with_jacobian(parameters, assignment, K, center_index)
    pose, angles = jac[:, :6], jac[:, 6:]
    marginal = angles - pose @ np.linalg.lstsq(pose, angles, rcond=1e-10)[0]
    _, singular, vt = np.linalg.svd(marginal, full_matrices=True)
    tolerance = max(1e-6, float(np.linalg.norm(angles)) * 1e-7)
    rank = int(np.sum(singular > tolerance))
    null = vt[rank:]
    individually = [not len(null) or float(np.linalg.norm(null[:, i])) < 1e-5 for i in range(2)]
    absent = [not any((j < 4) == (i == 0) for j in assignment) for i in range(2)]
    off_axis = center_index is not None and center_index in (2, 3, 4, 5)
    std = [None, None]
    if rank:
        propagation = vt[:rank].T / singular[:rank]
        deviations = np.rad2deg(np.linalg.norm(propagation, axis=1) * sigma_px)
        std = [float(deviations[i]) if individually[i] else None for i in range(2)]
    return {
        'angle_rank': rank, 'individual_identifiable': individually,
        'absent_layers': absent, 'off_axis_anchor': off_axis,
        'coupled_sum_only': not off_axis and not any(absent),
        'marginal_singular_values': singular.tolist(), 'null_directions': null.tolist(),
        'linearized_std_deg': std,
        'status': ['unobserved' if absent[i] else 'coupled_or_degenerate' if not individually[i]
                   else 'weak' if std[i] is not None and std[i] > 5 else 'locally_observed'
                   for i in range(2)],
    }


def axis_observability(parameters, assignment, K, center_index, sigma_px):
    """无向活动轴在相机坐标的局部灵敏度；层角的规范自由度不自动破坏轴。"""
    axis = cv2.Rodrigues(parameters[:3])[0][:, 2]
    _, jac = project_with_jacobian(parameters, assignment, K, center_index)
    scales = np.array([1., 1., 1., 3., 3., 3., 1., 1.])
    _, singular, vt = np.linalg.svd(jac * scales, full_matrices=True)
    rank = int(np.sum(singular > max(1e-6, singular[0] * 1e-8)))
    derivative = np.zeros((3, 8))
    for j in range(3):
        delta = np.eye(3)[j] * 1e-6
        derivative[:, j] = (cv2.Rodrigues(parameters[:3] + delta)[0][:, 2] -
                             cv2.Rodrigues(parameters[:3] - delta)[0][:, 2]) / 2e-6
    derivative *= scales
    null_motion = float(np.linalg.norm(derivative @ vt[rank:].T))
    identifiable = null_motion < 1e-5
    std_deg = sensitivity = local_budget = None
    if identifiable:
        propagation = derivative @ vt[:rank].T / singular[:rank]
        sensitivity = float(np.rad2deg(np.linalg.svd(propagation, compute_uv=False)[0]))
        std_deg = sensitivity * sigma_px
        local_budget = 10. / (3. * sensitivity) if sensitivity > 0 else None
    return {'axis_camera': axis.tolist(), 'axis_locally_identifiable': identifiable,
            'axis_linearized_std_deg': std_deg, 'axis_null_motion': null_motion,
            'axis_sensitivity_deg_per_px': sensitivity,
            # 仅固定对应的局部线性3倍标准差标度，不是全局保证或已校准置信区间。
            'axis_local_sigma_budget_10deg_3std_px': local_budget}


@lru_cache(maxsize=1)
def all_quartet_representatives():
    cross = [orbit.representative for orbit in assignment_orbits()]
    same = sorted({d4_assignment_key(p) for p in itertools.permutations(range(4))})
    return tuple(cross + same)


def quotient_seeds(points, assignment, K, *, algebraic=True, grid=True):
    seeds = []
    crosses = any(i < 4 for i in assignment) and any(i >= 4 for i in assignment)
    if algebraic and crosses:
        try:
            result, _ = solve_projective_template_full(
                build_assignment_system(points, assignment, K), bank=default_bank(), native=True)
            bearings = image_bearings(points, K)
            for root in result.roots:
                z = root.real
                if not np.all(np.isfinite(z)) or np.min(z[:4]) <= 0 or np.linalg.norm(z[4:]) < 1e-7:
                    continue
                phi = math.atan2(z[5], z[4])
                if abs(phi) > math.pi / 2 + 1e-6:
                    continue
                objects, _ = object_geometry(assignment, [phi], quotient=True)
                rv, tv, _ = _recover_pose(objects, bearings * z[:4, None])
                if tv[2, 0] <= 3:
                    continue
                q = np.r_[rv.ravel(), tv.ravel(), phi]
                source = 'real_root' if np.max(abs(root.imag)) < 1e-7 else 'complex_real_part'
                seeds.append((q, source))
        except (RuntimeError, ValueError, np.linalg.LinAlgError, FloatingPointError):
            pass
    if grid or not crosses or not seeds:
        grid_degrees = (-60, -30, 0, 30, 60) if crosses else (0,)
        for angle in grid_degrees:
            phi = math.radians(angle)
            objects, _ = object_geometry(assignment, [phi], quotient=True)
            try:
                result = cv2.solvePnPGeneric(objects, points, K, None, flags=cv2.SOLVEPNP_SQPNP)
                for rv, tv in zip(result[1], result[2]):
                    if tv[2, 0] > 3:
                        seeds.append((np.r_[rv.ravel(), tv.ravel(), phi], 'pnp_angle_grid'))
            except cv2.error:
                continue
    unique = []
    for parameters, source in seeds:
        if any(np.linalg.norm(parameters - old[0]) < 1e-5 for old in unique):
            continue
        projected, _ = project_with_jacobian(parameters, assignment, K, quotient=True)
        score = float(np.mean((projected - points)**2))
        unique.append((parameters, source, score))
    return sorted(unique, key=lambda item: item[2])


def full_initial(q, assignment, center, center_index, K):
    phi = float(q[6])
    theta1 = phi / 2
    if center_index in (2, 3, 4, 5):
        split = split_layer_angles_from_center(center, center_index, K, q[:3], q[3:6], math.degrees(phi))
        theta1 = math.radians(split.theta1_deg)
    # 在两层角允许区间内保持当前 phi。
    theta1 = float(np.clip(theta1, max(-math.pi / 4, phi - math.pi / 4),
                            min(math.pi / 4, phi + math.pi / 4)))
    c, s = math.cos(theta1), math.sin(theta1)
    rz = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.]])
    rv = cv2.Rodrigues(cv2.Rodrigues(q[:3])[0] @ rz)[0].ravel()
    return np.r_[rv, q[3:6], theta1, phi - theta1]


def solve_noisy_candidates(corners, centers, K, sigma_px, *, assignments=None,
                           seeds_per_orbit=4, algebraic=True, grid=True,
                           center_indices=(0, 1, 2, 3, 4, 5), angle_cover=True):
    """输入只含无序像素/内参/误差尺度；不读取 GT 或噪声延拓起点。"""
    started = time.perf_counter()
    corners = np.asarray(corners, float).reshape(-1, 2)
    centers = np.asarray(centers, float).reshape(-1, 2)
    if not np.isfinite(sigma_px) or sigma_px < 0:
        raise ValueError('sigma_px 必须是有限非负数')
    if len(corners) != 4 or len(centers) > 1:
        return [], {'status': 'unsupported_point_count', 'seconds': time.perf_counter() - started,
                    'reason': '此研究接口支持4角+0/1中心；不能从当前输入可靠命名缺失层'}
    assignments = all_quartet_representatives() if assignments is None else tuple(assignments)
    # 对 sigma=0 保留数值容差；sigma>0 是每坐标标准差或 RMS 标度。
    gate = max(.03, 3. * sigma_px)
    candidates = []
    stats = {'orbits': len(assignments), 'quotient_fits': 0, 'full_fits': 0, 'gate_rms_px': gate}
    for assignment in assignments:
        quotient_candidates = []
        for start, source, _ in quotient_seeds(corners, assignment, K, algebraic=algebraic, grid=grid)[:seeds_per_orbit]:
            q, rms, _ = refine(start, assignment, corners, K, quotient=True)
            stats['quotient_fits'] += 1
            if rms > gate * math.sqrt((4 + len(centers)) / 4):
                continue
            if any(np.linalg.norm(q - old[0]) < 1e-3 for old in quotient_candidates):
                continue
            quotient_candidates.append((q, source))
        for q, source in quotient_candidates:
            for center_index in center_indices if len(centers) else (None,):
                center = centers[0] if len(centers) else None
                start = full_initial(q, assignment, center, center_index, K)
                pixels = np.vstack([corners, centers])
                p, rms, max_error = refine(start, assignment, pixels, K, center_index)
                stats['full_fits'] += 1
                if rms > gate or max_error > max(.05, 5 * sigma_px):
                    continue
                if any(old.assignment == assignment and old.center_index == center_index
                       and np.linalg.norm(p - old.parameters) < 1e-3 for old in candidates):
                    continue
                observability = angle_observability(p, assignment, K, center_index, sigma_px)
                candidates.append(NoisyCandidate(assignment, center_index, p, rms, max_error, observability, source))
    # 噪声可行域在多个角度类别间可能横跨；每个类别保留可行代表。
    # 这避免只返回一个漂移的MLE而丢掉仍满足观测容差的小角度候选。
    stats['profile_fits'] = 0
    if angle_cover and sigma_px > 0:
        regions = ((-45., -8.), (-8., 8.), (8., 45.))
        for base in list(candidates):
            if not base.observable['off_axis_anchor']:
                continue
            layer_regions = [((-45., 45.),) if absent else regions
                             for absent in base.observable['absent_layers']]
            for bounds in itertools.product(*layer_regions):
                if all(lo <= a <= hi for a, (lo, hi) in zip(base.theta_deg, bounds)):
                    continue
                p, rms, max_error = refine(base.parameters, base.assignment,
                                           np.vstack([corners, centers]), K, base.center_index,
                                           angle_bounds=bounds)
                stats['profile_fits'] += 1
                if rms > gate or max_error > max(.05, 5 * sigma_px):
                    continue
                if any(old.assignment == base.assignment and old.center_index == base.center_index
                       and np.linalg.norm(p - old.parameters) < 1e-3 for old in candidates):
                    continue
                candidates.append(NoisyCandidate(
                    base.assignment, base.center_index, p, rms, max_error,
                    angle_observability(p, base.assignment, K, base.center_index, sigma_px),
                    'angle_region:' + str(bounds)))
    candidates.sort(key=lambda candidate: candidate.rms_px)
    axis_groups = []
    for candidate in candidates:
        axis_report = axis_observability(candidate.parameters, candidate.assignment, K,
                                         candidate.center_index, sigma_px)
        candidate.observable.update(axis_report)
        axis = np.array(axis_report['axis_camera'])
        for group in axis_groups:
            if math.degrees(math.acos(np.clip(abs(axis @ group['axis_camera']), 0., 1.))) <= 10.:
                group['candidates'] += 1
                break
        else:
            axis_groups.append({'axis_camera': axis.tolist(), 'candidates': 1,
                                'representative_rms_px': candidate.rms_px})
    support_patterns = sorted({(tuple(c.observable['absent_layers']),
                                c.observable['coupled_sum_only']) for c in candidates})
    if not candidates:
        axis_status = 'no_candidate'
    elif len(axis_groups) > 1:
        axis_status = 'multiple_axes_feasible'
    elif (candidates[0].observable['axis_linearized_std_deg'] is None or
          candidates[0].observable['axis_linearized_std_deg'] > 3.):
        axis_status = 'locally_weak'
    else:
        axis_status = 'locally_stable_single_cluster'
    stats.update(status='ok' if candidates else 'no_candidates', candidates=len(candidates),
                 candidate_set_complete=False,
                 support_hypotheses=[{'absent_layers': absent, 'coupled_sum_only': coupled}
                                     for absent, coupled in support_patterns],
                 support_ambiguous=len(support_patterns) > 1,
                 axis_hypotheses=axis_groups, axis_ambiguous=len(axis_groups) > 1,
                 axis_status=axis_status,
                 seconds=time.perf_counter() - started)
    return candidates, stats
