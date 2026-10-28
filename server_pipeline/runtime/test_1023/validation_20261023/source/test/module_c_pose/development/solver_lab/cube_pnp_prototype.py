"""规范轴固定为 z、固定对应的 Cube-PnP 数值实根枚举原型。

该文件故意放在 test/module_c_pose/development/solver_lab 下，不接入生产 Module C。它验证的核心方程是：

    ||lambda_i b_i - lambda_j b_j||^2
        = ||X_i(theta1, theta2) - X_j(theta1, theta2)||^2

其中 b_i 是归一化相机射线，lambda_i 是正深度。右侧利用魔方两端层绕规范
z 轴旋转的特殊结构，并以 (cos(theta), sin(theta)) 将问题写成低次方程。

只输入无身份的中心/角点几何时，x/y/z 活动轴可由立方体本体对称旋转映射到
z 轴，并吸收到相机旋转 R 中。因此活动轴不是独立未知量，本原型固定 axis='z'。

当前实现通过覆盖角度初值 + 非线性最小二乘枚举数值实根，只用于验证真值召回；
它不是经过区间证明或 Gröbner 基验证的“严格完备”代数求根器。
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Iterable, List, Sequence, Tuple

import cv2
import numpy as np
from scipy.optimize import least_squares

from core.shared import CENTERS_3D, CORNERS_3D_BASE, get_dynamic_corners


@dataclass(frozen=True)
class CubePointRef:
    """一个有固定身份的模型关键点引用。"""

    kind: str  # "center" | "corner"
    index: int


@dataclass
class CubePnPSolution:
    """一个通过物理检查的数值实根。"""

    theta1_deg: float
    theta2_deg: float
    rvec: np.ndarray
    tvec: np.ndarray
    depths: np.ndarray
    equation_max_abs: float
    alignment_rms: float
    reprojection_rms_px: float


@dataclass
class IdentifiabilityReport:
    """固定对应重投影函数在给定参数处的局部可辨识报告。"""

    jacobian: np.ndarray
    singular_values: np.ndarray
    rank: int
    condition_number: float
    weakest_direction: np.ndarray


def model_points(
    refs: Sequence[CubePointRef],
    theta1_deg: float,
    theta2_deg: float,
) -> np.ndarray:
    """按 refs 顺序返回中心/动态角点三维坐标。"""
    corners = get_dynamic_corners("z", theta1_deg, theta2_deg)
    points = []
    for ref in refs:
        if ref.kind == "center":
            points.append(CENTERS_3D[ref.index])
        elif ref.kind == "corner":
            points.append(corners[ref.index])
        else:
            raise ValueError(f"unknown point kind: {ref.kind!r}")
    return np.asarray(points, dtype=np.float64)


def _model_points_from_cs(
    refs: Sequence[CubePointRef],
    c1: float,
    s1: float,
    c2: float,
    s2: float,
) -> np.ndarray:
    """直接由 sin/cos 变量生成规范 z 轴模型点，保持残差为多项式。

    正向 W/U 层使用 -theta1，反向 Y/D 层使用 +theta2；角点索引顺序与
    CORNERS_3D_BASE 一致，前四个属于 W/U 层，后四个属于 Y/D 层。
    """
    corners = CORNERS_3D_BASE.copy()
    top = corners[:4].copy()
    corners[:4, 0] = c1 * top[:, 0] + s1 * top[:, 1]
    corners[:4, 1] = -s1 * top[:, 0] + c1 * top[:, 1]
    bottom = corners[4:].copy()
    corners[4:, 0] = c2 * bottom[:, 0] - s2 * bottom[:, 1]
    corners[4:, 1] = s2 * bottom[:, 0] + c2 * bottom[:, 1]

    points = []
    for ref in refs:
        if ref.kind == "center":
            points.append(CENTERS_3D[ref.index])
        elif ref.kind == "corner":
            points.append(corners[ref.index])
        else:
            raise ValueError(f"unknown point kind: {ref.kind!r}")
    return np.asarray(points, dtype=np.float64)


def image_bearings(points_2d: np.ndarray, K: np.ndarray) -> np.ndarray:
    """二维像素坐标转为单位长度相机射线。"""
    points_2d = np.asarray(points_2d, dtype=np.float64).reshape(-1, 2)
    homog = np.column_stack([points_2d, np.ones(len(points_2d))])
    rays = (np.linalg.inv(K) @ homog.T).T
    return rays / np.linalg.norm(rays, axis=1, keepdims=True)


def _theta_from_cs(c: float, s: float) -> float:
    return math.degrees(math.atan2(s, c))


def _distance_residual(
    variables: np.ndarray,
    bearings: np.ndarray,
    refs: Sequence[CubePointRef],
) -> np.ndarray:
    """点对距离方程 + 两个单位圆方程，按魔方边长尺度归一化。"""
    n = len(refs)
    depths = variables[:n]
    c1, s1, c2, s2 = variables[n:n + 4]
    object_points = _model_points_from_cs(refs, c1, s1, c2, s2)

    scale2 = 9.0  # 魔方整体边长为 3，平方尺度为 9
    residuals = []
    for i in range(n):
        for j in range(i + 1, n):
            cos_alpha = float(np.dot(bearings[i], bearings[j]))
            lhs = (
                depths[i] * depths[i]
                + depths[j] * depths[j]
                - 2.0 * depths[i] * depths[j] * cos_alpha
            )
            delta = object_points[i] - object_points[j]
            rhs = float(np.dot(delta, delta))
            residuals.append((lhs - rhs) / scale2)

    residuals.append(c1 * c1 + s1 * s1 - 1.0)
    residuals.append(c2 * c2 + s2 * s2 - 1.0)
    return np.asarray(residuals, dtype=np.float64)


def _recover_pose(
    object_points: np.ndarray,
    camera_points: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, float]:
    """由两组三维点使用 Kabsch 恢复 proper rotation 与平移。"""
    object_mean = object_points.mean(axis=0)
    camera_mean = camera_points.mean(axis=0)
    x = object_points - object_mean
    y = camera_points - camera_mean
    U, _, Vt = np.linalg.svd(x.T @ y)
    R = Vt.T @ U.T
    if np.linalg.det(R) < 0:
        Vt[-1, :] *= -1.0
        R = Vt.T @ U.T
    t = camera_mean - R @ object_mean
    aligned = (R @ object_points.T).T + t
    rms = float(np.sqrt(np.mean(np.sum((aligned - camera_points) ** 2, axis=1))))
    rvec, _ = cv2.Rodrigues(R)
    return rvec.reshape(3, 1), t.reshape(3, 1), rms


def _reprojection_rms(
    object_points: np.ndarray,
    image_points: np.ndarray,
    rvec: np.ndarray,
    tvec: np.ndarray,
    K: np.ndarray,
) -> float:
    projected, _ = cv2.projectPoints(object_points, rvec, tvec, K, None)
    delta = projected.reshape(-1, 2) - image_points
    return float(np.sqrt(np.mean(np.sum(delta * delta, axis=1))))


def scaled_reprojection_jacobian(
    refs: Sequence[CubePointRef],
    K: np.ndarray,
    rvec: np.ndarray,
    tvec: np.ndarray,
    theta1_deg: float,
    theta2_deg: float,
    relative_step: float = 1e-4,
) -> IdentifiabilityReport:
    """计算 8 参数重投影函数的尺度化数值雅可比与 SVD。

    归一化参数的一单位分别代表：整体/层旋转 1 度、平移魔方边长的 1%。
    因而奇异值可解释为一次标准参数扰动造成的像素变化量，避免弧度、角度和
    长度单位直接混用。
    """
    q0 = np.concatenate([
        np.asarray(rvec, dtype=np.float64).reshape(3),
        np.asarray(tvec, dtype=np.float64).reshape(3),
        [math.radians(theta1_deg), math.radians(theta2_deg)],
    ])
    scales = np.array([
        math.radians(1.0), math.radians(1.0), math.radians(1.0),
        0.03, 0.03, 0.03,
        math.radians(1.0), math.radians(1.0),
    ], dtype=np.float64)

    def evaluate(q: np.ndarray) -> np.ndarray:
        pts = model_points(
            refs,
            math.degrees(float(q[6])),
            math.degrees(float(q[7])),
        )
        projected, _ = cv2.projectPoints(
            pts,
            q[:3].reshape(3, 1),
            q[3:6].reshape(3, 1),
            K,
            None,
        )
        return projected.reshape(-1)

    columns = []
    for k, scale in enumerate(scales):
        delta = np.zeros(8, dtype=np.float64)
        delta[k] = relative_step * scale
        columns.append((evaluate(q0 + delta) - evaluate(q0 - delta)) / (2.0 * relative_step))
    jacobian = np.column_stack(columns)
    _, singular_values, Vt = np.linalg.svd(jacobian, full_matrices=False)
    threshold = singular_values[0] * 1e-8 if singular_values.size else 0.0
    rank = int(np.sum(singular_values > threshold))
    condition = (
        float(singular_values[0] / singular_values[-1])
        if singular_values.size and singular_values[-1] > threshold
        else math.inf
    )
    weakest = Vt[-1].copy() if Vt.size else np.empty((0,), dtype=np.float64)
    return IdentifiabilityReport(
        jacobian=jacobian,
        singular_values=singular_values,
        rank=rank,
        condition_number=condition,
        weakest_direction=weakest,
    )


def _initial_depths_from_pnp(
    refs: Sequence[CubePointRef],
    image_points: np.ndarray,
    bearings: np.ndarray,
    K: np.ndarray,
    theta1_deg: float,
    theta2_deg: float,
) -> np.ndarray | None:
    """以某个 theta 假设运行普通 PnP，仅为距离方程提供数值初值。"""
    object_points = model_points(refs, theta1_deg, theta2_deg)
    ok, rvec, tvec = cv2.solvePnP(
        object_points,
        image_points,
        K,
        None,
        flags=cv2.SOLVEPNP_EPNP,
    )
    if not ok:
        return None
    R, _ = cv2.Rodrigues(rvec)
    camera_points = (R @ object_points.T).T + tvec.reshape(1, 3)
    depths = np.sum(camera_points * bearings, axis=1)
    if not np.isfinite(depths).all() or np.any(depths <= 0):
        return None
    return depths


def _same_numeric_root(
    a: CubePnPSolution,
    b: CubePnPSolution,
    theta_tol_deg: float = 1e-3,
    depth_tol: float = 1e-4,
) -> bool:
    return (
        abs(a.theta1_deg - b.theta1_deg) < theta_tol_deg
        and abs(a.theta2_deg - b.theta2_deg) < theta_tol_deg
        and np.linalg.norm(a.depths - b.depths) < depth_tol
    )


def enumerate_fixed_correspondence_solutions(
    image_points: np.ndarray,
    refs: Sequence[CubePointRef],
    K: np.ndarray,
    theta_bounds_deg: Tuple[float, float] = (-45.0, 45.0),
    theta_seed_grid_deg: Iterable[float] = (-40.0, -20.0, 0.0, 20.0, 40.0),
    equation_tol: float = 1e-7,
    alignment_tol: float = 1e-5,
    reprojection_tol_px: float = 1e-3,
    max_nfev: int = 1000,
) -> List[CubePnPSolution]:
    """枚举规范 z 轴、固定对应下发现的物理有效数值实根。

    说明：覆盖角度初值并收集所有收敛到的不同根；当前版本只提供实验性完备性，
    不提供严格的“没有遗漏其他根”证明。
    """
    image_points = np.asarray(image_points, dtype=np.float64).reshape(-1, 2)
    if len(refs) != len(image_points):
        raise ValueError("refs and image_points must have the same length")
    if len(refs) < 4:
        raise ValueError("at least four fixed correspondences are required")

    bearings = image_bearings(image_points, K)
    seed_values = tuple(float(v) for v in theta_seed_grid_deg)
    solutions: List[CubePnPSolution] = []

    for theta1_seed in seed_values:
        for theta2_seed in seed_values:
            depths0 = _initial_depths_from_pnp(
                refs, image_points, bearings, K, theta1_seed, theta2_seed
            )
            if depths0 is None:
                continue
            x0 = np.concatenate([
                depths0,
                [
                    math.cos(math.radians(theta1_seed)),
                    math.sin(math.radians(theta1_seed)),
                    math.cos(math.radians(theta2_seed)),
                    math.sin(math.radians(theta2_seed)),
                ],
            ])
            lower = np.concatenate([
                np.full(len(refs), 1e-6),
                np.full(4, -1.05),
            ])
            upper = np.concatenate([
                np.full(len(refs), np.inf),
                np.full(4, 1.05),
            ])
            result = least_squares(
                _distance_residual,
                x0,
                args=(bearings, refs),
                bounds=(lower, upper),
                method="trf",
                loss="linear",
                xtol=1e-13,
                ftol=1e-13,
                gtol=1e-13,
                max_nfev=max_nfev,
            )
            residual = _distance_residual(result.x, bearings, refs)
            equation_max_abs = float(np.max(np.abs(residual)))
            if not result.success or equation_max_abs > equation_tol:
                continue

            n = len(refs)
            depths = result.x[:n]
            c1, s1, c2, s2 = result.x[n:n + 4]
            theta1 = _theta_from_cs(c1, s1)
            theta2 = _theta_from_cs(c2, s2)
            lo, hi = theta_bounds_deg
            if not (lo - 1e-8 <= theta1 <= hi + 1e-8):
                continue
            if not (lo - 1e-8 <= theta2 <= hi + 1e-8):
                continue

            object_points = model_points(refs, theta1, theta2)
            camera_points = depths[:, None] * bearings
            rvec, tvec, alignment_rms = _recover_pose(object_points, camera_points)
            if alignment_rms > alignment_tol:
                continue
            R, _ = cv2.Rodrigues(rvec)
            z_values = ((R @ object_points.T).T + tvec.reshape(1, 3))[:, 2]
            if np.any(z_values <= 0):
                continue
            reprojection_rms = _reprojection_rms(
                object_points, image_points, rvec, tvec, K
            )
            if reprojection_rms > reprojection_tol_px:
                continue

            candidate = CubePnPSolution(
                theta1_deg=theta1,
                theta2_deg=theta2,
                rvec=rvec,
                tvec=tvec,
                depths=depths.copy(),
                equation_max_abs=equation_max_abs,
                alignment_rms=alignment_rms,
                reprojection_rms_px=reprojection_rms,
            )
            if not any(_same_numeric_root(candidate, old) for old in solutions):
                solutions.append(candidate)

    solutions.sort(key=lambda s: (s.reprojection_rms_px, s.equation_max_abs))
    return solutions
