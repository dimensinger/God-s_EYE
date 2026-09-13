"""数值 action-matrix 原型的一般布局与秩一对称布局回归测试。"""

from __future__ import annotations

from pathlib import Path
import sys

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(PROJECT_ROOT))

from core.shared import camera_matrix  # noqa: E402
from cube_2x2_action_matrix import solve_action_matrix_full  # noqa: E402
from cube_2x2_polynomial import (  # noqa: E402
    build_corner_quotient_system,
    ground_truth_variables,
    quotient_pose,
)
from cube_pnp_identity_fixtures import generate_identity_fixtures  # noqa: E402
from cube_pnp_prototype import model_points  # noqa: E402


def main() -> None:
    K = camera_matrix(800, 720)
    fixtures = generate_identity_fixtures()
    for fixture_index, expected_dimension, expected_complete in (
        (0, 32, 2),
        (56, 16, 4),
    ):
        fixture = fixtures[fixture_index]
        pixels, _ = cv2.projectPoints(
            model_points(
                fixture.corner_refs, fixture.theta1_deg, fixture.theta2_deg
            ),
            fixture.rvec, fixture.tvec, K, None,
        )
        pixels = pixels.reshape(-1, 2)
        full = build_corner_quotient_system(pixels, fixture.corner_refs, K)
        target = ground_truth_variables(
            pixels, fixture.corner_refs, K,
            quotient_pose(fixture.rvec, fixture.theta1_deg), fixture.tvec,
            fixture.theta1_deg + fixture.theta2_deg,
        )
        result, omitted, _, attempts = solve_action_matrix_full(full)
        relative_errors = np.linalg.norm(result.roots - target, axis=1) / (
            1.0 + np.maximum(
                np.linalg.norm(result.roots, axis=1), np.linalg.norm(target)
            )
        )
        complete = [
            root for root in result.roots
            if np.max(np.abs(full.evaluate(root))) < 1e-7
        ]
        print(
            f"{fixture.label}: roots={len(result.roots)} complete={len(complete)} "
            f"qdim={result.diagnostics.quotient_dimension} omit={omitted} "
            f"attempts={attempts} gt={np.min(relative_errors):.3e}"
        )
        assert len(result.roots) == 32
        assert len(complete) == expected_complete
        assert result.diagnostics.quotient_dimension == expected_dimension
        assert np.min(relative_errors) < 1e-7
        assert np.max(result.residuals) < 1e-7


if __name__ == "__main__":
    main()
