"""一角度四角点商模型、秩和距离不变量测试。"""

from __future__ import annotations

import itertools
from pathlib import Path
import sys

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(PROJECT_ROOT))

from core.shared import CENTERS_3D, camera_matrix  # noqa: E402
from cube_2x2_polynomial import (  # noqa: E402
    PAIR_ORDER,
    build_corner_quotient_system,
    cross_layer_distance_invariant,
    ground_truth_variables,
    quotient_corner_points,
    quotient_pose,
    split_layer_angles_from_center,
)
from cube_pnp_prototype import CubePointRef, model_points  # noqa: E402
from test_cube_pnp_completeness import build_cases  # noqa: E402


def main() -> None:
    _, rvec, tvec, theta1, theta2 = build_cases()[0]
    K = camera_matrix(1920, 1080)
    phi = theta1 + theta2
    quotient_rvec = quotient_pose(rvec, theta1)
    cases = {
        "2+2": (0, 2, 5, 7),
        "1+3": (0, 4, 5, 7),
    }
    for label, indices in cases.items():
        refs = tuple(CubePointRef("corner", index) for index in indices)
        points = quotient_corner_points(refs, phi)
        image_points, _ = cv2.projectPoints(points, quotient_rvec, tvec, K, None)
        image_points = image_points.reshape(-1, 2)
        original_points, _ = cv2.projectPoints(
            model_points(refs, theta1, theta2), rvec, tvec, K, None
        )
        gauge_error = float(np.max(np.abs(image_points - original_points.reshape(-1, 2))))
        full = build_corner_quotient_system(image_points, refs, K)
        unreduced = build_corner_quotient_system(
            image_points, refs, K, reduce_with_unit_circle=False
        )
        variables = ground_truth_variables(
            image_points, refs, K, quotient_rvec, tvec, phi
        )
        residual = float(np.max(np.abs(full.evaluate(variables))))
        reduction_error = float(np.max(np.abs(full.evaluate(variables) - unreduced.evaluate(variables))))
        rank = int(np.linalg.matrix_rank(full.jacobian(variables), tol=1e-8))
        square_ranks = []
        for omitted in PAIR_ORDER:
            square = build_corner_quotient_system(
                image_points, refs, K, omit_pair=omitted
            )
            square_ranks.append(int(np.linalg.matrix_rank(square.jacobian(variables), tol=1e-8)))
        invariant = cross_layer_distance_invariant(refs)
        invariant_residual = None
        if invariant is not None:
            bearings = __import__("cube_pnp_polynomial").image_bearings(image_points, K)
            invariant_residual = invariant.evaluate(variables[:4], bearings)
            assert invariant.coefficient_residual < 1e-10
            assert abs(invariant_residual) < 1e-8
        print(
            f"{label}: full={full.quadratic.shape[0]}x{full.quadratic.shape[1]} "
            f"gauge={gauge_error:.3e}px residual={residual:.3e} "
            f"reduction={reduction_error:.3e} "
            f"rank={rank} square_ranks={square_ranks} "
            f"invariant={invariant_residual}"
        )
        assert residual < 1e-10
        assert reduction_error < 1e-10
        assert gauge_error < 1e-10
        assert rank == 6
        assert max(square_ranks) == 6

    center_index = 3
    center_image, _ = cv2.projectPoints(
        CENTERS_3D[[center_index]], rvec, tvec, K, None
    )
    split = split_layer_angles_from_center(
        center_image.reshape(2), center_index, K, quotient_rvec, tvec, phi
    )
    print(
        f"center split: theta=({split.theta1_deg:.12f},{split.theta2_deg:.12f}) "
        f"circle={split.circle_residual:.3e} linear={split.linear_residual:.3e} "
        f"sigma_min={split.sigma_min:.3e}"
    )
    assert abs(split.theta1_deg - theta1) < 1e-10
    assert abs(split.theta2_deg - theta2) < 1e-10
    assert split.circle_residual < 1e-10
    assert split.linear_residual < 1e-10

    invariant_count = 0
    for top in itertools.combinations(range(4), 2):
        for bottom in itertools.combinations(range(4, 8), 2):
            refs = tuple(CubePointRef("corner", index) for index in top + bottom)
            invariant = cross_layer_distance_invariant(refs)
            assert invariant is not None
            assert invariant.coefficient_residual < 1e-10
            invariant_count += 1
    print(f"2+2 invariant layouts: {invariant_count}/36")

    try:
        split_layer_angles_from_center(
            center_image.reshape(2), 0, K, quotient_rvec, tvec, phi
        )
    except ValueError:
        pass
    else:
        raise AssertionError("an axial center must not split theta1 and theta2")


if __name__ == "__main__":
    main()
