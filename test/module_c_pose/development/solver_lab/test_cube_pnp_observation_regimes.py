"""不同中心/角点观测组合的局部可辨识性回归测试。"""

from __future__ import annotations

import math
from pathlib import Path
import sys

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(PROJECT_ROOT))

from core.shared import camera_matrix  # noqa: E402
from cube_2x2_polynomial import quotient_corner_points, quotient_pose  # noqa: E402
from cube_pnp_prototype import (  # noqa: E402
    CubePointRef,
    scaled_reprojection_jacobian,
)
from test_cube_pnp_completeness import build_cases  # noqa: E402


def _refs(centers: tuple[int, ...], corners: tuple[int, ...]) -> tuple[CubePointRef, ...]:
    return tuple(CubePointRef("center", i) for i in centers) + tuple(
        CubePointRef("corner", i) for i in corners
    )


def _quotient_rank(
    corner_indices: tuple[int, ...],
    K: np.ndarray,
    quotient_rvec: np.ndarray,
    tvec: np.ndarray,
    phi_deg: float,
) -> tuple[int, np.ndarray]:
    """商模型 [r_bar, t, phi] 的尺度化数值雅可比秩。"""
    refs = tuple(CubePointRef("corner", i) for i in corner_indices)
    q0 = np.concatenate([
        quotient_rvec.reshape(3),
        tvec.reshape(3),
        [math.radians(phi_deg)],
    ])
    scales = np.array([
        math.radians(1.0), math.radians(1.0), math.radians(1.0),
        0.03, 0.03, 0.03,
        math.radians(1.0),
    ])

    def evaluate(q: np.ndarray) -> np.ndarray:
        points = quotient_corner_points(refs, math.degrees(float(q[6])))
        projected, _ = cv2.projectPoints(
            points, q[:3].reshape(3, 1), q[3:6].reshape(3, 1), K, None
        )
        return projected.reshape(-1)

    columns = []
    for k, scale in enumerate(scales):
        delta = np.zeros(7)
        delta[k] = 1e-4 * scale
        columns.append((evaluate(q0 + delta) - evaluate(q0 - delta)) / 2e-4)
    singular_values = np.linalg.svd(np.column_stack(columns), compute_uv=False)
    rank = int(np.sum(singular_values > singular_values[0] * 1e-8))
    return rank, singular_values


def main() -> None:
    _, rvec, tvec, theta1, theta2 = build_cases()[0]
    K = camera_matrix(1920, 1080)
    quotient_rvec = quotient_pose(rvec, theta1)
    phi = theta1 + theta2

    # 名称使用“中心数C+角点数V”；期望秩针对原始8参数模型。
    cases = {
        "0C+4V_2+2": (_refs((), (0, 2, 5, 7)), 7),
        "0C+4V_1+3": (_refs((), (0, 4, 5, 7)), 7),
        "0C+4V_same_layer": (_refs((), (0, 1, 2, 3)), 6),
        "0C+5V_cross_layer": (_refs((), (0, 1, 2, 5, 7)), 7),
        "1C_axial+4V": (_refs((0,), (0, 2, 5, 7)), 7),
        "1C_off_axis+4V": (_refs((2,), (0, 2, 5, 7)), 8),
        "1C_off_axis+3V_cross_layer": (_refs((2,), (0, 5, 7)), 8),
        "1C_off_axis+3V_same_layer": (_refs((2,), (0, 1, 2)), 7),
        "2C_off_axis+2V_cross_layer": (_refs((2, 4), (0, 5)), 8),
        "4C+0V": (_refs((0, 2, 4, 5), ()), 6),
    }
    for label, (refs, expected_rank) in cases.items():
        report = scaled_reprojection_jacobian(
            refs, K, rvec, tvec, theta1, theta2
        )
        sigma_min = report.singular_values[-1]
        print(
            f"{label:34s} rank={report.rank}/8 "
            f"sigma_min={sigma_min:.3e}"
        )
        assert report.rank == expected_rank

    quotient_cases = {
        "0C+4V_2+2": ((0, 2, 5, 7), 7),
        "0C+4V_1+3": ((0, 4, 5, 7), 7),
        "0C+4V_same_layer": ((0, 1, 2, 3), 6),
        "0C+5V_cross_layer": ((0, 1, 2, 5, 7), 7),
    }
    for label, (indices, expected_rank) in quotient_cases.items():
        rank, singular_values = _quotient_rank(
            indices, K, quotient_rvec, tvec, phi
        )
        print(
            f"quotient {label:25s} rank={rank}/7 "
            f"sigma_min={singular_values[-1]:.3e}"
        )
        assert rank == expected_rank


if __name__ == "__main__":
    main()
