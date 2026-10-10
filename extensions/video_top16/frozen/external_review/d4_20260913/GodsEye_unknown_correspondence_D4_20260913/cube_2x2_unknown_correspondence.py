"""无身份四角点的一角度对应枚举、D4 轨道和无损几何过滤。"""

from __future__ import annotations

from dataclasses import dataclass
import itertools
import math
from typing import Iterable, Sequence

import cv2
import numpy as np

from cube_2x2_polynomial import (
    PAIR_ORDER,
    build_corner_quotient_system,
    quotient_corner_points,
    split_layer_angles_from_center,
)
from cube_geometry import CENTERS_3D
from cube_pnp_polynomial import image_bearings
from cube_pnp_prototype import CubePointRef, _recover_pose, _reprojection_rms
from cube_pnp_symmetry import CUBE_Z_SYMMETRIES


Assignment = tuple[int, int, int, int]


@dataclass(frozen=True)
class AssignmentOrbit:
    representative: Assignment
    members: tuple[Assignment, ...]
    distance_signature: tuple[tuple[int, int, int], ...]


@dataclass(frozen=True)
class QuotientCandidate:
    assignment: Assignment
    root: np.ndarray
    phi_deg: float
    quotient_rvec: np.ndarray
    tvec: np.ndarray
    alignment_rms: float
    reprojection_rms_px: float


@dataclass(frozen=True)
class FullPoseCandidate:
    assignment: Assignment
    center_index: int
    theta1_deg: float
    theta2_deg: float
    rvec: np.ndarray
    tvec: np.ndarray
    center_reprojection_px: float
    split_sigma_min: float


def enumerate_cross_layer_assignments() -> tuple[Assignment, ...]:
    """枚举 8P4 中排除全在同一层的 48 个映射，共 1632 个。"""
    assignments = tuple(
        tuple(int(index) for index in item)
        for item in itertools.permutations(range(8), 4)
        if any(index < 4 for index in item)
        and any(index >= 4 for index in item)
    )
    if len(assignments) != 1632:
        raise RuntimeError("cross-layer assignment count must be 1632")
    return assignments


def d4_assignment_key(assignment: Sequence[int]) -> Assignment:
    assignment = tuple(int(index) for index in assignment)
    return min(
        tuple(int(symmetry.corner_permutation[index]) for index in assignment)
        for symmetry in CUBE_Z_SYMMETRIES
    )


def distance_polynomial_signature(
    assignment: Sequence[int],
) -> tuple[tuple[int, int, int], ...]:
    """六个模型距离的 ``a+b*cos(phi)+d*sin(phi)`` 精确整数签名。

    该签名与相机、像素和深度无关。用 phi=0/90/180 度的整数坐标距离恢复
    三个系数，避免把浮点图像数据混入对应等价类定义。
    """
    refs = tuple(CubePointRef("corner", int(index)) for index in assignment)
    points0 = quotient_corner_points(refs, 0.0)
    points90 = quotient_corner_points(refs, 90.0)
    points180 = quotient_corner_points(refs, 180.0)
    signature = []
    for i, j in PAIR_ORDER:
        values = [
            int(round(float(np.sum((points[i] - points[j]) ** 2))))
            for points in (points0, points90, points180)
        ]
        a = (values[0] + values[2]) // 2
        b = (values[0] - values[2]) // 2
        d = values[1] - a
        signature.append((a, b, d))
    return tuple(signature)


def assignment_orbits(
    assignments: Iterable[Assignment] | None = None,
) -> tuple[AssignmentOrbit, ...]:
    """按 D4 分组，并断言它与距离多项式不变量的分组完全相同。"""
    assignments = tuple(assignments or enumerate_cross_layer_assignments())
    by_d4: dict[Assignment, list[Assignment]] = {}
    by_distance: dict[tuple[tuple[int, int, int], ...], list[Assignment]] = {}
    for assignment in assignments:
        by_d4.setdefault(d4_assignment_key(assignment), []).append(assignment)
        by_distance.setdefault(distance_polynomial_signature(assignment), []).append(assignment)
    d4_partition = {
        frozenset(members) for members in by_d4.values()
    }
    distance_partition = {
        frozenset(members) for members in by_distance.values()
    }
    if d4_partition != distance_partition:
        raise RuntimeError("D4 and distance-polynomial partitions disagree")
    result = tuple(
        AssignmentOrbit(
            representative=key,
            members=tuple(sorted(members)),
            distance_signature=distance_polynomial_signature(key),
        )
        for key, members in sorted(by_d4.items())
    )
    if len(result) != 204 or any(len(orbit.members) != 8 for orbit in result):
        raise RuntimeError("expected 204 free D4 orbits of size eight")
    return result


def refs_for_assignment(assignment: Sequence[int]) -> tuple[CubePointRef, ...]:
    return tuple(CubePointRef("corner", int(index)) for index in assignment)


def build_assignment_system(
    image_points: np.ndarray,
    assignment: Sequence[int],
    K: np.ndarray,
):
    return build_corner_quotient_system(
        image_points, refs_for_assignment(assignment), K
    )


def redundant_equation_roots(
    system,
    roots: np.ndarray,
    *,
    imaginary_tol: float = 1e-8,
    equation_tol: float = 1e-7,
) -> np.ndarray:
    """以未参与方形求解的冗余距离式保留完整七式的实、正深度根。"""
    roots = np.asarray(roots)
    keep = []
    for root in roots:
        if float(np.max(np.abs(root.imag))) > imaginary_tol:
            continue
        real = root.real
        if np.any(real[:4] <= 0.0):
            continue
        if float(np.max(np.abs(system.evaluate(real)))) > equation_tol:
            continue
        phi = math.degrees(math.atan2(float(real[5]), float(real[4])))
        if -90.0 - 1e-8 <= phi <= 90.0 + 1e-8:
            keep.append(real)
    return np.asarray(keep, dtype=np.float64).reshape(-1, 6)


def recover_quotient_candidates(
    image_points: np.ndarray,
    assignment: Assignment,
    K: np.ndarray,
    roots: np.ndarray,
    *,
    alignment_tol: float = 1e-7,
    reprojection_tol_px: float = 1e-4,
) -> list[QuotientCandidate]:
    """从完整七式的实正深度根恢复 proper pose，并拒绝镜像刚体对齐。"""
    image_points = np.asarray(image_points, dtype=np.float64).reshape(4, 2)
    bearings = image_bearings(image_points, K)
    refs = refs_for_assignment(assignment)
    candidates = []
    for root in roots:
        phi = math.degrees(math.atan2(float(root[5]), float(root[4])))
        object_points = quotient_corner_points(refs, phi)
        camera_points = root[:4, None] * bearings
        rvec, tvec, alignment_rms = _recover_pose(object_points, camera_points)
        if alignment_rms > alignment_tol:
            continue
        reprojection_rms = _reprojection_rms(
            object_points, image_points, rvec, tvec, K
        )
        if reprojection_rms > reprojection_tol_px:
            continue
        candidates.append(QuotientCandidate(
            assignment=assignment,
            root=np.asarray(root).copy(),
            phi_deg=phi,
            quotient_rvec=rvec,
            tvec=tvec,
            alignment_rms=alignment_rms,
            reprojection_rms_px=reprojection_rms,
        ))
    return candidates


def split_unknown_center_candidates(
    candidates: Sequence[QuotientCandidate],
    center_2d: np.ndarray,
    K: np.ndarray,
    *,
    center_indices: Sequence[int] = (2, 3, 4, 5),
    angle_bound_deg: float = 45.0,
    split_tolerance: float = 1e-6,
    reprojection_tolerance_px: float = 1e-4,
) -> list[FullPoseCandidate]:
    """枚举离轴中心身份，将商姿态无迭代拆回两个层角和完整姿态。"""
    center_2d = np.asarray(center_2d, dtype=np.float64).reshape(2)
    result = []
    for candidate in candidates:
        quotient_rotation, _ = cv2.Rodrigues(candidate.quotient_rvec)
        for center_index in center_indices:
            split = split_layer_angles_from_center(
                center_2d, int(center_index), K,
                candidate.quotient_rvec, candidate.tvec, candidate.phi_deg,
            )
            if (
                split.circle_residual > split_tolerance
                or split.linear_residual > split_tolerance
                or abs(split.theta1_deg) > angle_bound_deg + 1e-8
                or abs(split.theta2_deg) > angle_bound_deg + 1e-8
            ):
                continue
            angle = math.radians(split.theta1_deg)
            c, s = math.cos(angle), math.sin(angle)
            rotation_z = np.array([
                [c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0],
            ])
            rvec, _ = cv2.Rodrigues(quotient_rotation @ rotation_z)
            projected, _ = cv2.projectPoints(
                CENTERS_3D[int(center_index)].reshape(1, 3),
                rvec, candidate.tvec, K, None,
            )
            center_error = float(np.linalg.norm(projected.reshape(2) - center_2d))
            if center_error > reprojection_tolerance_px:
                continue
            result.append(FullPoseCandidate(
                assignment=candidate.assignment,
                center_index=int(center_index),
                theta1_deg=split.theta1_deg,
                theta2_deg=split.theta2_deg,
                rvec=rvec.reshape(3, 1),
                tvec=candidate.tvec.copy(),
                center_reprojection_px=center_error,
                split_sigma_min=split.sigma_min,
            ))
    return result


def systems_equal(left, right, tolerance: float = 1e-12) -> bool:
    return (
        np.allclose(left.quadratic, right.quadratic, atol=tolerance, rtol=0.0)
        and np.allclose(left.linear, right.linear, atol=tolerance, rtol=0.0)
        and np.allclose(left.constant, right.constant, atol=tolerance, rtol=0.0)
    )
