"""Cube-PnP 第一阶段：规范 z 轴/固定对应的无噪声真值包含性验证。

运行：
    python test/module_c_pose/development/solver_lab/test_cube_pnp_completeness.py

本测试不调用旧 solve_pose_v1，也不使用 bbox、Hough、颜色或时间先验。
求解器只看到可见中心/角点的二维坐标、相机内参和固定对应。活动轴规范为 z；
x/y/z 的差异由魔方本体坐标系旋转吸收到相机姿态 R 中。
"""

from __future__ import annotations

import math
from pathlib import Path
import sys
from typing import List, Sequence, Tuple

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(PROJECT_ROOT))

from core.shared import (  # noqa: E402
    CENTERS_3D,
    CORNER_NAMES,
    FACE_ID_TO_LETTER,
    camera_matrix,
    get_dynamic_corners,
    visible_faces,
)
from cube_pnp_prototype import (  # noqa: E402
    CubePointRef,
    CubePnPSolution,
    enumerate_fixed_correspondence_solutions,
    model_points,
)


IMG_W, IMG_H = 1920, 1080
COLOR_TO_FACE = {"G": "F", "B": "B", "R": "R", "O": "L", "W": "U", "Y": "D"}
CORNER_ADJACENT_FACES = {
    name: tuple(COLOR_TO_FACE[color] for color in name.split("_"))
    for name in CORNER_NAMES
}


def compose_rvec(rx_deg: float, ry_deg: float, rz_deg: float) -> np.ndarray:
    """以 Rz @ Ry @ Rx 组合一个确定的测试姿态。"""
    Rx, _ = cv2.Rodrigues(np.array([math.radians(rx_deg), 0.0, 0.0]))
    Ry, _ = cv2.Rodrigues(np.array([0.0, math.radians(ry_deg), 0.0]))
    Rz, _ = cv2.Rodrigues(np.array([0.0, 0.0, math.radians(rz_deg)]))
    rvec, _ = cv2.Rodrigues(Rz @ Ry @ Rx)
    return rvec.reshape(3, 1)


def visible_refs(rvec: np.ndarray) -> List[CubePointRef]:
    """返回当前白模姿态下可见的中心和外角身份。"""
    R, _ = cv2.Rodrigues(rvec)
    center_normals_camera = CENTERS_3D @ R.T
    visible_center_ids = np.where(center_normals_camera[:, 2] < -1e-6)[0]
    face_set = visible_faces(rvec)

    refs = [CubePointRef("center", int(i)) for i in visible_center_ids]
    refs.extend(
        CubePointRef("corner", i)
        for i, name in enumerate(CORNER_NAMES)
        if any(face in face_set for face in CORNER_ADJACENT_FACES[name])
    )
    return refs


def project_oracle(
    refs: Sequence[CubePointRef],
    theta1_deg: float,
    theta2_deg: float,
    rvec: np.ndarray,
    tvec: np.ndarray,
    K: np.ndarray,
) -> np.ndarray:
    points_3d = model_points(refs, theta1_deg, theta2_deg)
    points_2d, _ = cv2.projectPoints(points_3d, rvec, tvec, K, None)
    return points_2d.reshape(-1, 2)


def rotation_error_deg(rvec_a: np.ndarray, rvec_b: np.ndarray) -> float:
    Ra, _ = cv2.Rodrigues(rvec_a)
    Rb, _ = cv2.Rodrigues(rvec_b)
    delta = Ra @ Rb.T
    cosine = float(np.clip((np.trace(delta) - 1.0) / 2.0, -1.0, 1.0))
    return math.degrees(math.acos(cosine))


def solution_error(
    solution: CubePnPSolution,
    rvec_gt: np.ndarray,
    tvec_gt: np.ndarray,
    theta1_gt: float,
    theta2_gt: float,
) -> Tuple[float, float, float]:
    rerr = rotation_error_deg(solution.rvec, rvec_gt)
    terr = float(np.linalg.norm(solution.tvec - tvec_gt))
    theta_err = max(
        abs(solution.theta1_deg - theta1_gt),
        abs(solution.theta2_deg - theta2_gt),
    )
    return rerr, terr, theta_err


def random_rvec(rng: np.random.Generator) -> np.ndarray:
    """Shoemake 均匀四元数采样，返回 OpenCV rvec。"""
    u1, u2, u3 = rng.random(3)
    qx = math.sqrt(1.0 - u1) * math.sin(2.0 * math.pi * u2)
    qy = math.sqrt(1.0 - u1) * math.cos(2.0 * math.pi * u2)
    qz = math.sqrt(u1) * math.sin(2.0 * math.pi * u3)
    qw = math.sqrt(u1) * math.cos(2.0 * math.pi * u3)
    x, y, z, w = qx, qy, qz, qw
    R = np.array([
        [1 - 2 * (y*y + z*z), 2 * (x*y - z*w), 2 * (x*z + y*w)],
        [2 * (x*y + z*w), 1 - 2 * (x*x + z*z), 2 * (y*z - x*w)],
        [2 * (x*z - y*w), 2 * (y*z + x*w), 1 - 2 * (x*x + y*y)],
    ], dtype=np.float64)
    rvec, _ = cv2.Rodrigues(R)
    return rvec.reshape(3, 1)


def build_cases() -> List[Tuple[str, np.ndarray, np.ndarray, float, float]]:
    """规范 z 轴下覆盖手工边界案例和固定种子的随机一般位置。"""
    r1 = compose_rvec(-52.0, -31.0, 8.0)
    r2 = compose_rvec(-61.0, 24.0, -13.0)
    cases = [
        ("both_a", r1, np.array([[0.4], [-0.3], [14.0]]), 22.0, -15.0),
        ("both_b", r2, np.array([[-0.7], [0.5], [12.0]]), -18.0, 27.0),
        ("single_top", r2, np.array([[-0.7], [0.5], [12.0]]), 25.0, 0.0),
        ("single_bottom", r1, np.array([[0.4], [-0.3], [14.0]]), 0.0, -29.0),
        ("zero", r2, np.array([[-0.7], [0.5], [12.0]]), 0.0, 0.0),
        ("boundary", r1, np.array([[0.4], [-0.3], [14.0]]), 44.0, -43.0),
    ]
    rng = np.random.default_rng(20260909)
    for i in range(18):
        rvec = random_rvec(rng)
        tvec = np.array([
            [rng.uniform(-1.2, 1.2)],
            [rng.uniform(-0.8, 0.8)],
            [rng.uniform(10.0, 20.0)],
        ])
        theta1, theta2 = rng.uniform(-44.0, 44.0, size=2)
        cases.append((f"random_{i:02d}", rvec, tvec, float(theta1), float(theta2)))
    return cases


def main() -> None:
    K = camera_matrix(IMG_W, IMG_H)
    failures = []

    print("case             points roots  best_R_deg  best_t      best_theta_deg  recalled")
    print("-" * 88)
    for label, rvec_gt, tvec_gt, theta1_gt, theta2_gt in build_cases():
        refs = visible_refs(rvec_gt)
        image_points = project_oracle(
            refs, theta1_gt, theta2_gt, rvec_gt, tvec_gt, K
        )
        solutions = enumerate_fixed_correspondence_solutions(
            image_points,
            refs,
            K,
        )
        errors = [
            solution_error(sol, rvec_gt, tvec_gt, theta1_gt, theta2_gt)
            for sol in solutions
        ]
        if errors:
            best = min(errors, key=lambda e: max(e[0], e[1], e[2]))
        else:
            best = (math.inf, math.inf, math.inf)
        recalled = best[0] < 1e-3 and best[1] < 1e-4 and best[2] < 1e-3
        center_count = sum(ref.kind == "center" for ref in refs)
        corner_count = sum(ref.kind == "corner" for ref in refs)
        print(
            f"{label:<16} {center_count}C+{corner_count}V  {len(solutions):>3}  "
            f"{best[0]:>10.3e}  {best[1]:>9.3e}  {best[2]:>14.3e}  "
            f"{'YES' if recalled else 'NO'}"
        )
        if not recalled:
            failures.append(label)

    if failures:
        raise SystemExit(f"GT recall failed: {', '.join(failures)}")
    print("\nGT recall: all noiseless fixed-correspondence cases passed.")


if __name__ == "__main__":
    main()
