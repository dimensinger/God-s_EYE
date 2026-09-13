"""无身份中心/角点的 Cube-PnP 对应假设生成与全点验证原型。"""

from __future__ import annotations

from dataclasses import dataclass
import itertools
import math
from typing import Sequence

import cv2
import numpy as np
from scipy.optimize import least_squares, linear_sum_assignment

from core.module_c_pose.geometry_pnp import (
    _visible_center_indices,
    _visible_corner_indices,
    establish_correspondences,
    joint_residual_hard,
    solve_pose_v1,
)
from core.shared import CENTERS_3D, CORNERS_3D_BASE, get_dynamic_corners
from cube_pnp_all_roots import AllRootsReport, solve_all_roots
from cube_pnp_polynomial import build_four_point_system, ground_truth_variables
from cube_pnp_prototype import (
    CubePointRef,
    CubePnPSolution,
    enumerate_fixed_correspondence_solutions,
    model_points,
)
from cube_pnp_symmetry import (
    CUBE_Z_SYMMETRIES,
    canonical_mapping_key,
    transform_solution,
)


_CORNER_CENTER_ADJACENCY = CORNERS_3D_BASE @ CENTERS_3D.T > 0.0


@dataclass
class AssignmentValidation:
    center_map: np.ndarray
    corner_map: np.ndarray
    rms_px: float
    max_px: float
    residuals_px: np.ndarray


@dataclass
class CorrespondenceHypothesis:
    center_map: np.ndarray
    corner_map: np.ndarray
    rvec: np.ndarray
    tvec: np.ndarray
    theta1_deg: float
    theta2_deg: float
    validation: AssignmentValidation
    source_cost: float


@dataclass(frozen=True)
class MinimalQuartet:
    image_points: np.ndarray
    refs: tuple[CubePointRef, ...]
    observation_keys: tuple[tuple[str, int], ...]
    sigma_min: float


@dataclass
class UnknownCorrespondenceSolution:
    solution: CubePnPSolution
    validation: AssignmentValidation
    source_hypothesis_rank: int
    quartet: MinimalQuartet


@dataclass
class UnknownCorrespondenceReport:
    generated_candidate_count: int
    distinct_hypothesis_count: int
    screened_hypothesis_count: int
    root_hypothesis_count: int
    all_root_reports: list[AllRootsReport]
    solutions: list[UnknownCorrespondenceSolution]
    hypotheses: list[CorrespondenceHypothesis]


def _assignment(
    observed: np.ndarray,
    projected: np.ndarray,
    model_indices: np.ndarray,
) -> tuple[np.ndarray, np.ndarray] | None:
    observed = np.asarray(observed, dtype=np.float64).reshape(-1, 2)
    if len(observed) == 0:
        return np.empty(0, dtype=int), np.empty(0, dtype=np.float64)
    if len(projected) < len(observed):
        return None
    cost = np.linalg.norm(observed[:, None, :] - projected[None, :, :], axis=2)
    obs_idx, local_model_idx = linear_sum_assignment(cost)
    mapping = np.full(len(observed), -1, dtype=int)
    residual = np.full(len(observed), math.inf, dtype=np.float64)
    mapping[obs_idx] = model_indices[local_model_idx]
    residual[obs_idx] = cost[obs_idx, local_model_idx]
    return mapping, residual


def _project_with_rotation(
    points_3d: np.ndarray,
    rotation_matrix: np.ndarray,
    tvec: np.ndarray,
    K: np.ndarray,
) -> np.ndarray:
    """已知旋转矩阵时直接执行无畸变针孔投影，避免重复 Rodrigues。"""
    camera_points = (
        np.asarray(points_3d, dtype=np.float64) @ rotation_matrix.T
        + np.asarray(tvec, dtype=np.float64).reshape(1, 3)
    )
    normalized = camera_points[:, :2] / camera_points[:, 2:3]
    return normalized * np.array([K[0, 0], K[1, 1]]) + np.array([K[0, 2], K[1, 2]])


def validate_pose_with_all_points(
    centers_2d: np.ndarray,
    corners_2d: np.ndarray,
    K: np.ndarray,
    rvec: np.ndarray,
    tvec: np.ndarray,
    theta1_deg: float,
    theta2_deg: float,
    *,
    rotation_matrix: np.ndarray | None = None,
    dynamic_corners: np.ndarray | None = None,
) -> AssignmentValidation | None:
    """按当前姿态生成可见模型点，并对全部观测做类型内一对一分配。"""
    if rotation_matrix is None:
        rotation_matrix, _ = cv2.Rodrigues(rvec)
    center_camera_z = (CENTERS_3D @ rotation_matrix.T)[:, 2]
    visible_centers = np.where(center_camera_z < -1e-3)[0]
    projected_centers = _project_with_rotation(
        CENTERS_3D[visible_centers], rotation_matrix, tvec, K
    )
    center_assignment = _assignment(
        centers_2d, projected_centers, visible_centers
    )
    if center_assignment is None:
        return None

    visible_faces = center_camera_z < 0.0
    visible_corners = np.where(
        np.any(_CORNER_CENTER_ADJACENCY[:, visible_faces], axis=1)
    )[0]
    if dynamic_corners is None:
        dynamic_corners = get_dynamic_corners("z", theta1_deg, theta2_deg)
    projected_corners = _project_with_rotation(
        dynamic_corners[visible_corners], rotation_matrix, tvec, K
    )
    corner_assignment = _assignment(
        corners_2d, projected_corners, visible_corners
    )
    if corner_assignment is None:
        return None

    center_map, center_residual = center_assignment
    corner_map, corner_residual = corner_assignment
    residuals = np.concatenate([center_residual, corner_residual])
    return AssignmentValidation(
        center_map=center_map,
        corner_map=corner_map,
        rms_px=float(np.sqrt(np.mean(residuals * residuals))),
        max_px=float(np.max(residuals)),
        residuals_px=residuals,
    )


def _fixed_mapping_residual_and_jacobian(
    params: np.ndarray,
    center_map: np.ndarray,
    corner_map: np.ndarray,
    centers_2d: np.ndarray,
    corners_2d: np.ndarray,
    K: np.ndarray,
    *,
    compute_jacobian: bool,
) -> tuple[np.ndarray, np.ndarray | None]:
    """固定对应的重投影残差及 8 参数解析雅可比。

    OpenCV 直接给出投影对 rvec/tvec 的前六列导数；层角导数由
    ``d projection / d camera_point @ R @ d corner / d theta`` 得到。
    theta 参数以弧度计，因此不需要额外的度数缩放。
    """
    params = np.asarray(params, dtype=np.float64)
    rvec = params[:3].reshape(3, 1)
    tvec = params[3:6].reshape(3, 1)
    theta1_deg = math.degrees(params[6])
    theta2_deg = math.degrees(params[7])
    center_map = np.asarray(center_map, dtype=int)
    corner_map = np.asarray(corner_map, dtype=int)
    centers_2d = np.asarray(centers_2d, dtype=np.float64).reshape(-1, 2)
    corners_2d = np.asarray(corners_2d, dtype=np.float64).reshape(-1, 2)
    residual = np.full(
        2 * (len(centers_2d) + len(corners_2d)), 100.0, dtype=np.float64
    )
    jacobian = (
        np.zeros((len(residual), 8), dtype=np.float64)
        if compute_jacobian else None
    )

    valid_centers = np.where(center_map >= 0)[0]
    if len(valid_centers):
        object_centers = CENTERS_3D[center_map[valid_centers]]
        projected, projection_jacobian = cv2.projectPoints(
            object_centers, rvec, tvec, K, None
        )
        rows = (2 * valid_centers[:, None] + np.arange(2)).reshape(-1)
        residual[rows] = (
            centers_2d[valid_centers] - projected.reshape(-1, 2)
        ).reshape(-1)
        if jacobian is not None:
            jacobian[rows, :6] = -projection_jacobian[:, :6]

    valid_corners = np.where(corner_map >= 0)[0]
    if len(valid_corners):
        dynamic_corners = get_dynamic_corners("z", theta1_deg, theta2_deg)
        model_ids = corner_map[valid_corners]
        object_corners = dynamic_corners[model_ids]
        projected, projection_jacobian = cv2.projectPoints(
            object_corners, rvec, tvec, K, None
        )
        row_offset = 2 * len(centers_2d)
        rows = (row_offset + 2 * valid_corners[:, None] + np.arange(2)).reshape(-1)
        residual[rows] = (
            corners_2d[valid_corners] - projected.reshape(-1, 2)
        ).reshape(-1)
        if jacobian is not None:
            jacobian[rows, :6] = -projection_jacobian[:, :6]
            R, _ = cv2.Rodrigues(rvec)
            camera_points = (R @ object_corners.T).T + tvec.reshape(1, 3)
            fx, fy = float(K[0, 0]), float(K[1, 1])
            for local_index, (model_id, point, camera_point) in enumerate(
                zip(model_ids, object_corners, camera_points)
            ):
                x_camera, y_camera, z_camera = camera_point
                projection_wrt_camera = np.array([
                    [fx / z_camera, 0.0, -fx * x_camera / (z_camera * z_camera)],
                    [0.0, fy / z_camera, -fy * y_camera / (z_camera * z_camera)],
                ])
                if model_id < 4:
                    corner_derivative = np.array([point[1], -point[0], 0.0])
                    theta_column = 6
                else:
                    corner_derivative = np.array([-point[1], point[0], 0.0])
                    theta_column = 7
                image_derivative = projection_wrt_camera @ (R @ corner_derivative)
                jacobian[rows[2 * local_index:2 * local_index + 2], theta_column] = -image_derivative

    return residual, jacobian


def _fixed_mapping_residual(
    params: np.ndarray,
    center_map: np.ndarray,
    corner_map: np.ndarray,
    centers_2d: np.ndarray,
    corners_2d: np.ndarray,
    K: np.ndarray,
) -> np.ndarray:
    return _fixed_mapping_residual_and_jacobian(
        params, center_map, corner_map, centers_2d, corners_2d, K,
        compute_jacobian=False,
    )[0]


def _fixed_mapping_jacobian(
    params: np.ndarray,
    center_map: np.ndarray,
    corner_map: np.ndarray,
    centers_2d: np.ndarray,
    corners_2d: np.ndarray,
    K: np.ndarray,
) -> np.ndarray:
    jacobian = _fixed_mapping_residual_and_jacobian(
        params, center_map, corner_map, centers_2d, corners_2d, K,
        compute_jacobian=True,
    )[1]
    assert jacobian is not None
    return jacobian


def _polish_mapping_seed(
    center_map: np.ndarray,
    corner_map: np.ndarray,
    rvec: np.ndarray,
    tvec: np.ndarray,
    theta1_deg: float,
    theta2_deg: float,
    centers_2d: np.ndarray,
    corners_2d: np.ndarray,
    K: np.ndarray,
    source_cost: float,
) -> CorrespondenceHypothesis | None:
    """固定新映射重新优化，直到映射和姿态自洽。"""
    params = np.concatenate([
        rvec.reshape(3),
        tvec.reshape(3),
        [math.radians(theta1_deg), math.radians(theta2_deg)],
    ])
    lower = np.array([-np.inf] * 6 + [-math.pi / 4.0, -math.pi / 4.0])
    upper = np.array([+np.inf] * 6 + [+math.pi / 4.0, +math.pi / 4.0])
    for _ in range(3):
        polished = least_squares(
            _fixed_mapping_residual,
            params,
            jac=_fixed_mapping_jacobian,
            args=(center_map, corner_map, centers_2d, corners_2d, K),
            bounds=(lower, upper),
            method="trf",
            loss="linear",
            xtol=1e-9,
            ftol=1e-9,
            gtol=1e-9,
            max_nfev=150,
        )
        params = polished.x
        rvec = params[:3].reshape(3, 1)
        tvec = params[3:6].reshape(3, 1)
        theta1_deg = math.degrees(params[6])
        theta2_deg = math.degrees(params[7])
        validation = validate_pose_with_all_points(
            centers_2d, corners_2d, K,
            rvec, tvec, theta1_deg, theta2_deg,
        )
        if validation is None:
            return None
        new_center_map = validation.center_map
        new_corner_map = validation.corner_map
        if (
            np.array_equal(new_center_map, center_map)
            and np.array_equal(new_corner_map, corner_map)
        ):
            break
        center_map, corner_map = new_center_map, new_corner_map

    return CorrespondenceHypothesis(
        center_map=validation.center_map,
        corner_map=validation.corner_map,
        rvec=rvec,
        tvec=tvec,
        theta1_deg=theta1_deg,
        theta2_deg=theta2_deg,
        validation=validation,
        source_cost=source_cost,
    )


def generate_discrete_correspondence_hypotheses(
    centers_2d: np.ndarray,
    corners_2d: np.ndarray,
    K: np.ndarray,
    *,
    theta_grid_deg: Sequence[float] = (-40.0, 0.0, 40.0),
    theta_pairs_deg: Sequence[tuple[float, float]] | None = None,
    canonical_center_index: int = 3,
    max_raw_mappings: int = 256,
    max_polished_hypotheses: int = 128,
    quotient_symmetry: bool = True,
    polish_hypotheses: bool = True,
) -> tuple[list[CorrespondenceHypothesis], int]:
    """显式枚举规范中心+三角点对应，以额外点误差筛选。

    将任一非轴向中心通过绕 z 的本体对称规范到 M3；因此不需要重复枚举四个
    侧面中心。原始 GT 可在最后展开对称群，当前输出是规范等价类代表。
    """
    centers_2d = np.asarray(centers_2d, dtype=np.float64).reshape(-1, 2)
    corners_2d = np.asarray(corners_2d, dtype=np.float64).reshape(-1, 2)
    if len(centers_2d) < 1 or len(corners_2d) < 3:
        return [], 0

    best_raw: dict[
        tuple[tuple[int, ...], tuple[int, ...]],
        tuple[float, np.ndarray, np.ndarray, float, float, AssignmentValidation],
    ] = {}
    raw_pose_count = 0
    stabilizer = [
        symmetry
        for symmetry in CUBE_Z_SYMMETRIES
        if symmetry.center_permutation[canonical_center_index] == canonical_center_index
    ]
    model_corner_assignments = []
    for assignment in itertools.permutations(range(8), 3):
        if not any(index < 4 for index in assignment):
            continue
        if not any(index >= 4 for index in assignment):
            continue
        if quotient_symmetry:
            orbit = [
                tuple(symmetry.corner_permutation[list(assignment)].tolist())
                for symmetry in stabilizer
            ]
            if tuple(assignment) != min(orbit):
                continue
        model_corner_assignments.append(assignment)
    theta_pairs = (
        tuple((float(theta1), float(theta2)) for theta1, theta2 in theta_pairs_deg)
        if theta_pairs_deg is not None
        else tuple(
            (float(theta1), float(theta2))
            for theta1 in theta_grid_deg
            for theta2 in theta_grid_deg
        )
    )
    if not theta_pairs:
        raise ValueError("at least one theta pair is required")
    dynamic_by_theta = {
        pair: get_dynamic_corners("z", pair[0], pair[1]) for pair in theta_pairs
    }
    for center_obs in range(len(centers_2d)):
        for corner_obs_ids in itertools.combinations(range(len(corners_2d)), 3):
            image_minimal = np.vstack([
                centers_2d[center_obs],
                corners_2d[list(corner_obs_ids)],
            ])
            for corner_model_ids in model_corner_assignments:
                for theta1, theta2 in theta_pairs:
                    dynamic_corners = dynamic_by_theta[(theta1, theta2)]
                    object_minimal = np.vstack([
                        CENTERS_3D[canonical_center_index],
                        dynamic_corners[list(corner_model_ids)],
                    ])
                    raw_pose_count += 1
                    ok, rvec, tvec = cv2.solvePnP(
                        object_minimal, image_minimal, K, None,
                        flags=cv2.SOLVEPNP_SQPNP,
                    )
                    if not ok:
                        continue
                    R, _ = cv2.Rodrigues(rvec)
                    camera_points = (
                        (R @ object_minimal.T).T + tvec.reshape(1, 3)
                    )
                    if np.any(camera_points[:, 2] <= 0.0):
                        continue
                    validation = validate_pose_with_all_points(
                        centers_2d, corners_2d, K,
                        rvec, tvec, theta1, theta2,
                        rotation_matrix=R,
                        dynamic_corners=dynamic_corners,
                    )
                    if validation is None:
                        continue
                    key = (
                        tuple(validation.center_map.tolist()),
                        tuple(validation.corner_map.tolist()),
                    )
                    old = best_raw.get(key)
                    if old is None or validation.rms_px < old[0]:
                        best_raw[key] = (
                            validation.rms_px,
                            rvec,
                            tvec,
                            float(theta1),
                            float(theta2),
                            validation,
                        )

    if quotient_symmetry:
        raw_by_orbit: dict[
            tuple[tuple[int, ...], tuple[int, ...]],
            tuple[float, np.ndarray, np.ndarray, float, float, AssignmentValidation],
        ] = {}
        for item in best_raw.values():
            validation = item[-1]
            orbit_key = canonical_mapping_key(
                validation.center_map, validation.corner_map
            )
            old = raw_by_orbit.get(orbit_key)
            if old is None or item[0] < old[0]:
                raw_by_orbit[orbit_key] = item
        raw_source = raw_by_orbit.values()
    else:
        raw_source = best_raw.values()
    ranked_raw = sorted(raw_source, key=lambda item: item[0])[:max_raw_mappings]
    if not polish_hypotheses:
        hypotheses = [
            CorrespondenceHypothesis(
                center_map=item[-1].center_map,
                corner_map=item[-1].corner_map,
                rvec=item[1],
                tvec=item[2],
                theta1_deg=item[3],
                theta2_deg=item[4],
                validation=item[-1],
                source_cost=item[0] * item[0],
            )
            for item in ranked_raw[:max_polished_hypotheses]
        ]
        return hypotheses, raw_pose_count

    polished_by_map: dict[
        tuple[tuple[int, ...], tuple[int, ...]], CorrespondenceHypothesis
    ] = {}
    for score, rvec, tvec, theta1, theta2, validation in ranked_raw:
        polished = _polish_mapping_seed(
            validation.center_map,
            validation.corner_map,
            rvec,
            tvec,
            theta1,
            theta2,
            centers_2d,
            corners_2d,
            K,
            score * score,
        )
        if polished is None:
            continue
        key = (
            tuple(polished.center_map.tolist()),
            tuple(polished.corner_map.tolist()),
        )
        old = polished_by_map.get(key)
        if old is None or polished.validation.rms_px < old.validation.rms_px:
            polished_by_map[key] = polished

    if quotient_symmetry:
        best_by_orbit: dict[
            tuple[tuple[int, ...], tuple[int, ...]], CorrespondenceHypothesis
        ] = {}
        for hypothesis in polished_by_map.values():
            orbit_key = canonical_mapping_key(
                hypothesis.center_map, hypothesis.corner_map
            )
            old = best_by_orbit.get(orbit_key)
            if old is None or hypothesis.validation.rms_px < old.validation.rms_px:
                best_by_orbit[orbit_key] = hypothesis
        source = best_by_orbit.values()
    else:
        source = polished_by_map.values()
    hypotheses = sorted(
        source, key=lambda item: item.validation.rms_px
    )[:max_polished_hypotheses]
    return hypotheses, raw_pose_count


def generate_correspondence_hypotheses(
    centers_2d: np.ndarray,
    corners_2d: np.ndarray,
    K: np.ndarray,
    *,
    n_candidates: int = 600,
    top_k: int = 48,
    theta_warm_starts_deg: Sequence[tuple[float, float]] = (
        (-35.0, -35.0), (-35.0, 0.0), (-35.0, 35.0),
        (0.0, -35.0), (0.0, 0.0), (0.0, 35.0),
        (35.0, -35.0), (35.0, 0.0), (35.0, 35.0),
    ),
    max_hypotheses: int = 32,
) -> tuple[list[CorrespondenceHypothesis], int]:
    """由覆盖搜索的连续候选提取并去重离散对应映射。"""
    centers_2d = np.asarray(centers_2d, dtype=np.float64).reshape(-1, 2)
    corners_2d = np.asarray(corners_2d, dtype=np.float64).reshape(-1, 2)
    all_observed = np.vstack([centers_2d, corners_2d])
    x0, y0 = np.floor(all_observed.min(axis=0) - 20.0).astype(int)
    x1, y1 = np.ceil(all_observed.max(axis=0) + 20.0).astype(int)

    result = solve_pose_v1(
        centers_2d,
        corners_2d,
        None,
        None,
        (int(x0), int(y0), int(x1), int(y1)),
        K,
        n_candidates=n_candidates,
        top_k=top_k,
        w_edge=0.0,
        w_bbox=0.0,
        max_nfev=400,
        f_scale=5.0,
        theta_warm_starts_deg=tuple(theta_warm_starts_deg),
    )

    best_by_mapping: dict[tuple[tuple[int, ...], tuple[int, ...]], CorrespondenceHypothesis] = {}
    continuous_count = 0
    for item in result.get("all_lm_results", []):
        continuous_count += 1
        center_map, corner_map = establish_correspondences(
            item["rvec"],
            item["tvec"],
            item["theta1_deg"],
            item["theta2_deg"],
            centers_2d,
            corners_2d,
            K,
        )
        params = np.concatenate([
            item["rvec"].reshape(3),
            item["tvec"].reshape(3),
            [math.radians(item["theta1_deg"]), math.radians(item["theta2_deg"])],
        ])
        lower = np.array([-np.inf] * 6 + [-math.pi / 4.0, -math.pi / 4.0])
        upper = np.array([+np.inf] * 6 + [+math.pi / 4.0, +math.pi / 4.0])
        # 对应是在上一姿态下重新识别的，必须固定新映射再优化；否则“映射正确”
        # 与“该映射下姿态自洽”是两回事。迭代至映射稳定，最多三轮。
        for _ in range(3):
            polished = least_squares(
                joint_residual_hard,
                params,
                args=(
                    center_map,
                    corner_map,
                    centers_2d,
                    corners_2d,
                    None,
                    None,
                    K,
                    None,
                    1.0,
                    1.0,
                    0.0,
                    0.0,
                ),
                bounds=(lower, upper),
                method="trf",
                loss="linear",
                xtol=1e-12,
                ftol=1e-12,
                gtol=1e-12,
                max_nfev=500,
            )
            params = polished.x
            rvec_polished = params[:3].reshape(3, 1)
            tvec_polished = params[3:6].reshape(3, 1)
            theta1_polished = math.degrees(params[6])
            theta2_polished = math.degrees(params[7])
            new_center_map, new_corner_map = establish_correspondences(
                rvec_polished,
                tvec_polished,
                theta1_polished,
                theta2_polished,
                centers_2d,
                corners_2d,
                K,
            )
            if (
                np.array_equal(new_center_map, center_map)
                and np.array_equal(new_corner_map, corner_map)
            ):
                break
            center_map, corner_map = new_center_map, new_corner_map

        validation = validate_pose_with_all_points(
            centers_2d,
            corners_2d,
            K,
            rvec_polished,
            tvec_polished,
            theta1_polished,
            theta2_polished,
        )
        if validation is None:
            continue
        center_map = validation.center_map
        corner_map = validation.corner_map
        key = (tuple(center_map.tolist()), tuple(corner_map.tolist()))
        hypothesis = CorrespondenceHypothesis(
            center_map=center_map,
            corner_map=corner_map,
            rvec=rvec_polished,
            tvec=tvec_polished,
            theta1_deg=theta1_polished,
            theta2_deg=theta2_polished,
            validation=validation,
            source_cost=float(item["cost"]),
        )
        previous = best_by_mapping.get(key)
        if previous is None or hypothesis.validation.rms_px < previous.validation.rms_px:
            best_by_mapping[key] = hypothesis

    hypotheses = sorted(
        best_by_mapping.values(),
        key=lambda hypothesis: (hypothesis.validation.rms_px, hypothesis.source_cost),
    )
    return hypotheses[:max_hypotheses], continuous_count


def select_minimal_quartet(
    hypothesis: CorrespondenceHypothesis,
    centers_2d: np.ndarray,
    corners_2d: np.ndarray,
    K: np.ndarray,
) -> MinimalQuartet | None:
    """从一个离散映射中选择目标雅可比最强的 1 中心 + 3 角点子集。"""
    candidates: list[MinimalQuartet] = []
    for center_obs, center_model in enumerate(hypothesis.center_map):
        if center_model < 0 or np.linalg.norm(CENTERS_3D[center_model, :2]) < 1e-12:
            continue
        for corner_obs_ids in itertools.combinations(range(len(corners_2d)), 3):
            corner_model_ids = [int(hypothesis.corner_map[i]) for i in corner_obs_ids]
            if any(index < 0 for index in corner_model_ids):
                continue
            if not any(index < 4 for index in corner_model_ids):
                continue
            if not any(index >= 4 for index in corner_model_ids):
                continue
            refs = (
                CubePointRef("center", int(center_model)),
                *(CubePointRef("corner", index) for index in corner_model_ids),
            )
            image_points = np.vstack([
                centers_2d[center_obs],
                corners_2d[list(corner_obs_ids)],
            ])
            system = build_four_point_system(image_points, refs, K)
            object_points = model_points(
                refs, hypothesis.theta1_deg, hypothesis.theta2_deg
            )
            z = ground_truth_variables(
                image_points,
                object_points,
                K,
                hypothesis.rvec,
                hypothesis.tvec,
                hypothesis.theta1_deg,
                hypothesis.theta2_deg,
            )
            singular_values = np.linalg.svd(system.jacobian(z), compute_uv=False)
            sigma_min = float(singular_values[-1])
            candidates.append(MinimalQuartet(
                image_points=image_points,
                refs=refs,
                observation_keys=(
                    ("center", center_obs),
                    *(("corner", index) for index in corner_obs_ids),
                ),
                sigma_min=sigma_min,
            ))
    return max(candidates, key=lambda candidate: candidate.sigma_min, default=None)


def validate_minimal_solution(
    solution: CubePnPSolution,
    centers_2d: np.ndarray,
    corners_2d: np.ndarray,
    K: np.ndarray,
) -> AssignmentValidation | None:
    return validate_pose_with_all_points(
        centers_2d,
        corners_2d,
        K,
        solution.rvec,
        solution.tvec,
        solution.theta1_deg,
        solution.theta2_deg,
    )


def solve_unknown_correspondence_noiseless(
    centers_2d: np.ndarray,
    corners_2d: np.ndarray,
    K: np.ndarray,
    *,
    numerical_gate_rms_px: float = 1e-3,
    validation_rms_px: float = 1e-4,
    validation_max_px: float = 1e-3,
    max_screen_hypotheses: int = 16,
    max_root_hypotheses: int = 8,
    generator_mode: str = "discrete",
    expand_symmetry_orbit: bool = True,
    generator_kwargs: dict | None = None,
    all_roots_kwargs: dict | None = None,
) -> UnknownCorrespondenceReport:
    """不读取 GT，经数值高召回筛选后逐一做全根确认和冗余点验证。"""
    generator_kwargs = {} if generator_kwargs is None else dict(generator_kwargs)
    all_roots_kwargs = {} if all_roots_kwargs is None else dict(all_roots_kwargs)
    if generator_mode == "discrete":
        hypotheses, generated_count = generate_discrete_correspondence_hypotheses(
            centers_2d, corners_2d, K, **generator_kwargs
        )
    elif generator_mode == "coarse":
        hypotheses, generated_count = generate_correspondence_hypotheses(
            centers_2d, corners_2d, K, **generator_kwargs
        )
    else:
        raise ValueError(f"unknown generator_mode: {generator_mode!r}")
    root_hypotheses: list[tuple[CorrespondenceHypothesis, MinimalQuartet]] = []
    screened_count = min(len(hypotheses), max_screen_hypotheses)
    for hypothesis in hypotheses[:screened_count]:
        quartet = select_minimal_quartet(hypothesis, centers_2d, corners_2d, K)
        if quartet is None:
            continue
        numerical_roots = enumerate_fixed_correspondence_solutions(
            quartet.image_points,
            quartet.refs,
            K,
        )
        viable = False
        for numerical_root in numerical_roots:
            numerical_validation = validate_minimal_solution(
                numerical_root, centers_2d, corners_2d, K
            )
            if (
                numerical_validation is not None
                and numerical_validation.rms_px <= numerical_gate_rms_px
            ):
                viable = True
                break
        if viable:
            root_hypotheses.append((hypothesis, quartet))
        if len(root_hypotheses) >= max_root_hypotheses:
            break

    all_root_reports: list[AllRootsReport] = []
    accepted: list[UnknownCorrespondenceSolution] = []
    for rank, (hypothesis, quartet) in enumerate(root_hypotheses):
        system = build_four_point_system(quartet.image_points, quartet.refs, K)
        root_report = solve_all_roots(
            system,
            quartet.image_points,
            quartet.refs,
            K,
            **all_roots_kwargs,
        )
        all_root_reports.append(root_report)
        for solution in root_report.physical_solutions:
            orbit = (
                [transform_solution(solution, symmetry) for symmetry in CUBE_Z_SYMMETRIES]
                if expand_symmetry_orbit else [solution]
            )
            for orbit_solution in orbit:
                validation = validate_minimal_solution(
                    orbit_solution, centers_2d, corners_2d, K
                )
                if validation is None:
                    continue
                if validation.rms_px > validation_rms_px:
                    continue
                if validation.max_px > validation_max_px:
                    continue
                candidate = UnknownCorrespondenceSolution(
                    solution=orbit_solution,
                    validation=validation,
                    source_hypothesis_rank=rank,
                    quartet=quartet,
                )
                duplicate = False
                R_candidate, _ = cv2.Rodrigues(candidate.solution.rvec)
                for old in accepted:
                    if not np.array_equal(
                        candidate.validation.center_map, old.validation.center_map
                    ):
                        continue
                    if not np.array_equal(
                        candidate.validation.corner_map, old.validation.corner_map
                    ):
                        continue
                    R_old, _ = cv2.Rodrigues(old.solution.rvec)
                    if (
                        np.linalg.norm(R_candidate - R_old) < 1e-7
                        and np.linalg.norm(candidate.solution.tvec - old.solution.tvec) < 1e-7
                        and abs(candidate.solution.theta1_deg - old.solution.theta1_deg) < 1e-6
                        and abs(candidate.solution.theta2_deg - old.solution.theta2_deg) < 1e-6
                    ):
                        duplicate = True
                        break
                if not duplicate:
                    accepted.append(candidate)

    accepted.sort(key=lambda candidate: candidate.validation.rms_px)
    return UnknownCorrespondenceReport(
        generated_candidate_count=generated_count,
        distinct_hypothesis_count=len(hypotheses),
        screened_hypothesis_count=screened_count,
        root_hypothesis_count=len(root_hypotheses),
        all_root_reports=all_root_reports,
        solutions=accepted,
        hypotheses=hypotheses,
    )
