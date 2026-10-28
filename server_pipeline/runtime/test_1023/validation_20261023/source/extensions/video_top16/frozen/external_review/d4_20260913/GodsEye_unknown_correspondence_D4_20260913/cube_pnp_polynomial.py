"""四点 Cube-PnP 的 8×8 二次多项式系统构造器。"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np

from cube_geometry import CENTERS_3D, CORNERS_3D_BASE


@dataclass
class QuadraticPolynomialSystem:
    """以 f_k(z)=z.T Q_k z + linear_k.T z + constant_k 表示方程组。"""

    quadratic: np.ndarray  # (8, 8, 8)，每个 Q_k 对称
    linear: np.ndarray     # (8, 8)
    constant: np.ndarray   # (8,)
    variable_names: tuple[str, ...]

    def evaluate(self, z: np.ndarray) -> np.ndarray:
        z = np.asarray(z)
        return (
            np.einsum("i,kij,j->k", z, self.quadratic, z)
            + self.linear @ z
            + self.constant
        )

    def jacobian(self, z: np.ndarray) -> np.ndarray:
        z = np.asarray(z)
        return 2.0 * np.einsum("kij,j->ki", self.quadratic, z) + self.linear

    def write_sparse_text(self, path: str | Path, coefficient_tol: float = 0.0) -> None:
        """写出供 Julia 同伦后端读取的稀疏单项式文本。

        每行格式为 `Q equation i j coefficient`、`L equation i coefficient` 或
        `C equation coefficient`；索引从 1 开始。Q 只写上三角并已合并交叉项。
        """
        output = Path(path)
        lines = ["# Cube-PnP sparse quadratic system; indices are 1-based"]
        equation_count = len(self.constant)
        variable_count = len(self.variable_names)
        for k in range(equation_count):
            for i in range(variable_count):
                for j in range(i, variable_count):
                    coefficient = self.quadratic[k, i, j]
                    if i != j:
                        coefficient *= 2.0
                    if abs(coefficient) > coefficient_tol:
                        lines.append(f"Q {k + 1} {i + 1} {j + 1} {coefficient:.17g}")
            for i in range(variable_count):
                coefficient = self.linear[k, i]
                if abs(coefficient) > coefficient_tol:
                    lines.append(f"L {k + 1} {i + 1} {coefficient:.17g}")
            if abs(self.constant[k]) > coefficient_tol:
                lines.append(f"C {k + 1} {self.constant[k]:.17g}")
        output.write_text("\n".join(lines) + "\n", encoding="utf-8")


def image_bearings(points_2d: np.ndarray, K: np.ndarray) -> np.ndarray:
    points_2d = np.asarray(points_2d, dtype=np.float64).reshape(-1, 2)
    homogeneous = np.column_stack([points_2d, np.ones(len(points_2d))])
    bearings = (np.linalg.inv(K) @ homogeneous.T).T
    return bearings / np.linalg.norm(bearings, axis=1, keepdims=True)


def _point_affine_form(ref) -> tuple[np.ndarray, np.ndarray]:
    """返回 X(w)=offset + coefficients@w，w=[c1,s1,c2,s2]。"""
    offset = np.zeros(3, dtype=np.float64)
    coefficients = np.zeros((3, 4), dtype=np.float64)

    if ref.kind == "center":
        offset[:] = CENTERS_3D[ref.index]
        return offset, coefficients
    if ref.kind != "corner":
        raise ValueError(f"unknown point kind: {ref.kind!r}")

    x, y, z = CORNERS_3D_BASE[ref.index]
    offset[2] = z
    if ref.index < 4:
        # W/U 层绕 -theta1：x'=c1*x+s1*y, y'=-s1*x+c1*y
        coefficients[0, 0] = x
        coefficients[0, 1] = y
        coefficients[1, 0] = y
        coefficients[1, 1] = -x
    else:
        # Y/D 层绕 +theta2：x'=c2*x-s2*y, y'=s2*x+c2*y
        coefficients[0, 2] = x
        coefficients[0, 3] = -y
        coefficients[1, 2] = y
        coefficients[1, 3] = x
    return offset, coefficients


def _add_cross_term(Q: np.ndarray, i: int, j: int, coefficient: float) -> None:
    """向 z.T Q z 加入 coefficient*z_i*z_j。"""
    if i == j:
        Q[i, i] += coefficient
    else:
        Q[i, j] += 0.5 * coefficient
        Q[j, i] += 0.5 * coefficient


def build_four_point_system(
    points_2d: np.ndarray,
    refs: Sequence,
    K: np.ndarray,
) -> QuadraticPolynomialSystem:
    """构造六条距离方程 + 两条单位圆方程。

    点对方程按 (0,1),(0,2),(0,3),(1,2),(1,3),(2,3) 排列。
    """
    if len(refs) != 4:
        raise ValueError("the minimal polynomial system requires exactly four correspondences")
    points_2d = np.asarray(points_2d, dtype=np.float64).reshape(-1, 2)
    if len(points_2d) != 4:
        raise ValueError("exactly four image points are required")

    bearings = image_bearings(points_2d, K)
    affine_forms = [_point_affine_form(ref) for ref in refs]
    quadratic = np.zeros((8, 8, 8), dtype=np.float64)
    linear = np.zeros((8, 8), dtype=np.float64)
    constant = np.zeros(8, dtype=np.float64)

    equation = 0
    for i in range(4):
        for j in range(i + 1, 4):
            Q = quadratic[equation]
            _add_cross_term(Q, i, i, 1.0)
            _add_cross_term(Q, j, j, 1.0)
            _add_cross_term(Q, i, j, -2.0 * float(np.dot(bearings[i], bearings[j])))

            offset_i, coeff_i = affine_forms[i]
            offset_j, coeff_j = affine_forms[j]
            delta_offset = offset_i - offset_j
            delta_coeff = coeff_i - coeff_j

            # 减去 ||delta_offset + delta_coeff*w||^2，w 位于 z[4:8]。
            quadratic[equation, 4:8, 4:8] -= delta_coeff.T @ delta_coeff
            linear[equation, 4:8] -= 2.0 * delta_coeff.T @ delta_offset
            constant[equation] -= float(np.dot(delta_offset, delta_offset))
            equation += 1

    quadratic[6, 4, 4] = 1.0
    quadratic[6, 5, 5] = 1.0
    constant[6] = -1.0
    quadratic[7, 6, 6] = 1.0
    quadratic[7, 7, 7] = 1.0
    constant[7] = -1.0

    return QuadraticPolynomialSystem(
        quadratic=quadratic,
        linear=linear,
        constant=constant,
        variable_names=("lambda0", "lambda1", "lambda2", "lambda3", "c1", "s1", "c2", "s2"),
    )


def ground_truth_variables(
    points_2d: np.ndarray,
    object_points: np.ndarray,
    K: np.ndarray,
    rvec: np.ndarray,
    tvec: np.ndarray,
    theta1_deg: float,
    theta2_deg: float,
) -> np.ndarray:
    """构造用于回代验收的 GT 变量向量。"""
    import cv2
    import math

    bearings = image_bearings(points_2d, K)
    R, _ = cv2.Rodrigues(np.asarray(rvec, dtype=np.float64).reshape(3, 1))
    camera_points = (R @ np.asarray(object_points).T).T + np.asarray(tvec).reshape(1, 3)
    depths = np.sum(camera_points * bearings, axis=1)
    return np.concatenate([
        depths,
        [
            math.cos(math.radians(theta1_deg)),
            math.sin(math.radians(theta1_deg)),
            math.cos(math.radians(theta2_deg)),
            math.sin(math.radians(theta2_deg)),
        ],
    ])
