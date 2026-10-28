"""把三阶魔方角点商去一个整体 z 转动后得到的一角度四点系统。"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Sequence

import cv2
import numpy as np

from cube_geometry import CENTERS_3D, CORNERS_3D_BASE
from cube_pnp_polynomial import QuadraticPolynomialSystem, image_bearings
from cube_pnp_prototype import CubePointRef


PAIR_ORDER = tuple((i, j) for i in range(4) for j in range(i + 1, 4))


@dataclass(frozen=True)
class DistanceInvariant:
    pairs: tuple[tuple[int, int], ...]
    weights: np.ndarray
    coefficient_residual: float

    def evaluate(self, depths: np.ndarray, bearings: np.ndarray) -> float:
        values = []
        for i, j in self.pairs:
            values.append(
                depths[i] ** 2
                + depths[j] ** 2
                - 2.0 * float(bearings[i] @ bearings[j]) * depths[i] * depths[j]
            )
        return float(self.weights @ np.asarray(values))


@dataclass(frozen=True)
class LayerAngleSplit:
    theta1_deg: float
    theta2_deg: float
    circle_residual: float
    linear_residual: float
    sigma_min: float


def _rz(angle_rad: float) -> np.ndarray:
    c, s = math.cos(angle_rad), math.sin(angle_rad)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def quotient_pose(rvec: np.ndarray, theta1_deg: float) -> np.ndarray:
    """吸收上层角度：R_bar = R Rz(-theta1)。"""
    rotation, _ = cv2.Rodrigues(np.asarray(rvec, dtype=np.float64).reshape(3, 1))
    quotient_rvec, _ = cv2.Rodrigues(rotation @ _rz(-math.radians(theta1_deg)))
    return quotient_rvec.reshape(3, 1)


def quotient_corner_points(refs: Sequence[CubePointRef], phi_deg: float) -> np.ndarray:
    """上层保持基准，下层只转 phi=theta1+theta2。"""
    phi = math.radians(phi_deg)
    rotation = _rz(phi)
    points = []
    for ref in refs:
        if ref.kind != "corner":
            raise ValueError("the quotient model accepts corner points only")
        point = CORNERS_3D_BASE[ref.index]
        points.append(point if ref.index < 4 else rotation @ point)
    return np.asarray(points, dtype=np.float64)


def _corner_affine(ref: CubePointRef) -> tuple[np.ndarray, np.ndarray]:
    """返回 X=offset+coeff@[c,s]。"""
    if ref.kind != "corner":
        raise ValueError("the quotient model accepts corner points only")
    x, y, z = CORNERS_3D_BASE[ref.index]
    if ref.index < 4:
        return np.array([x, y, z]), np.zeros((3, 2))
    offset = np.array([0.0, 0.0, z])
    coefficients = np.array([[x, -y], [y, x], [0.0, 0.0]])
    return offset, coefficients


def build_corner_quotient_system(
    points_2d: np.ndarray,
    refs: Sequence[CubePointRef],
    K: np.ndarray,
    *,
    omit_pair: tuple[int, int] | None = None,
    reduce_with_unit_circle: bool = True,
) -> QuadraticPolynomialSystem:
    """构造距离方程和单位圆；省略一个点对时得到 6×6 方形系统。"""
    if len(refs) != 4 or any(ref.kind != "corner" for ref in refs):
        raise ValueError("exactly four corner correspondences are required")
    bearings = image_bearings(points_2d, K)
    affine = [_corner_affine(ref) for ref in refs]
    pairs = [pair for pair in PAIR_ORDER if pair != omit_pair]
    equation_count = len(pairs) + 1
    quadratic = np.zeros((equation_count, 6, 6), dtype=np.float64)
    linear = np.zeros((equation_count, 6), dtype=np.float64)
    constant = np.zeros(equation_count, dtype=np.float64)

    for equation, (i, j) in enumerate(pairs):
        quadratic[equation, i, i] += 1.0
        quadratic[equation, j, j] += 1.0
        cross = -float(bearings[i] @ bearings[j])
        quadratic[equation, i, j] += cross
        quadratic[equation, j, i] += cross
        offset = affine[i][0] - affine[j][0]
        coefficients = affine[i][1] - affine[j][1]
        gram = coefficients.T @ coefficients
        if reduce_with_unit_circle:
            radius2 = 0.5 * float(np.trace(gram))
            if not np.allclose(gram, radius2 * np.eye(2), atol=1e-12):
                raise RuntimeError("corner rotation quadratic is not reducible by c²+s²=1")
            constant[equation] -= radius2
        else:
            quadratic[equation, 4:6, 4:6] -= gram
        linear[equation, 4:6] -= 2.0 * coefficients.T @ offset
        constant[equation] -= float(offset @ offset)

    quadratic[-1, 4, 4] = 1.0
    quadratic[-1, 5, 5] = 1.0
    constant[-1] = -1.0
    return QuadraticPolynomialSystem(
        quadratic=quadratic,
        linear=linear,
        constant=constant,
        variable_names=("lambda0", "lambda1", "lambda2", "lambda3", "c", "s"),
    )


def ground_truth_variables(
    points_2d: np.ndarray,
    refs: Sequence[CubePointRef],
    K: np.ndarray,
    quotient_rvec: np.ndarray,
    tvec: np.ndarray,
    phi_deg: float,
) -> np.ndarray:
    bearings = image_bearings(points_2d, K)
    points = quotient_corner_points(refs, phi_deg)
    rotation, _ = cv2.Rodrigues(quotient_rvec)
    camera = points @ rotation.T + np.asarray(tvec).reshape(1, 3)
    depths = np.sum(camera * bearings, axis=1)
    phi = math.radians(phi_deg)
    return np.concatenate([depths, [math.cos(phi), math.sin(phi)]])


def cross_layer_distance_invariant(refs: Sequence[CubePointRef]) -> DistanceInvariant | None:
    """求 2+2 分布中消去常数、cos(phi)、sin(phi) 的线性距离不变量。"""
    forms = [_corner_affine(ref) for ref in refs]
    cross_pairs = tuple(
        (i, j)
        for i, j in PAIR_ORDER
        if (refs[i].index < 4) != (refs[j].index < 4)
    )
    if len(cross_pairs) < 4:
        return None
    coefficients = []
    for i, j in cross_pairs:
        offset = forms[i][0] - forms[j][0]
        linear = forms[i][1] - forms[j][1]
        coefficients.append([
            # linear.T@linear = radius² I，单位圆上二次项等于 radius²。
            float(offset @ offset + 0.5 * np.trace(linear.T @ linear)),
            float(2.0 * offset @ linear[:, 0]),
            float(2.0 * offset @ linear[:, 1]),
        ])
    matrix = np.asarray(coefficients).T
    _, _, vt = np.linalg.svd(matrix)
    weights = vt[-1]
    weights /= np.max(np.abs(weights))
    return DistanceInvariant(
        pairs=cross_pairs,
        weights=weights,
        coefficient_residual=float(np.linalg.norm(matrix @ weights)),
    )


def split_layer_angles_from_center(
    center_2d: np.ndarray,
    center_index: int,
    K: np.ndarray,
    quotient_rvec: np.ndarray,
    tvec: np.ndarray,
    phi_deg: float,
) -> LayerAngleSplit:
    """由一个离轴中心线性恢复 theta1，再以 phi-theta1 得到 theta2。"""
    center = CENTERS_3D[center_index]
    if float(np.linalg.norm(center[:2])) < 1e-12:
        raise ValueError("an off-axis center is required to split the layer angles")
    rotation, _ = cv2.Rodrigues(np.asarray(quotient_rvec, dtype=np.float64).reshape(3, 1))
    x, y, z = center
    constant = rotation @ np.array([0.0, 0.0, z]) + np.asarray(tvec).reshape(3)
    cosine_column = rotation @ np.array([x, y, 0.0])
    sine_column = rotation @ np.array([-y, x, 0.0])
    pixel = np.asarray(center_2d, dtype=np.float64).reshape(2)
    normalized_x = (pixel[0] - K[0, 2]) / K[0, 0]
    normalized_y = (pixel[1] - K[1, 2]) / K[1, 1]
    matrix = np.array([
        [cosine_column[0] - normalized_x * cosine_column[2],
         sine_column[0] - normalized_x * sine_column[2]],
        [cosine_column[1] - normalized_y * cosine_column[2],
         sine_column[1] - normalized_y * sine_column[2]],
    ])
    rhs = np.array([
        normalized_x * constant[2] - constant[0],
        normalized_y * constant[2] - constant[1],
    ])
    singular_values = np.linalg.svd(matrix, compute_uv=False)
    cs, _, _, _ = np.linalg.lstsq(matrix, rhs, rcond=None)
    theta1 = math.degrees(math.atan2(cs[1], cs[0]))
    return LayerAngleSplit(
        theta1_deg=theta1,
        theta2_deg=phi_deg - theta1,
        circle_residual=float(abs(cs @ cs - 1.0)),
        linear_residual=float(np.linalg.norm(matrix @ cs - rhs)),
        sigma_min=float(singular_values[-1]),
    )
