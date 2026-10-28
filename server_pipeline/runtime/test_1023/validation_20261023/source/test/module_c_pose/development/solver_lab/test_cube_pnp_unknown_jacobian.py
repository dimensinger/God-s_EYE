"""固定映射解析雅可比与中心差分的一致性测试。"""

from __future__ import annotations

import math
from pathlib import Path
import sys

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(PROJECT_ROOT))

from core.shared import camera_matrix  # noqa: E402
from cube_pnp_unknown import _fixed_mapping_jacobian, _fixed_mapping_residual  # noqa: E402
from test_cube_pnp_completeness import build_cases, project_oracle  # noqa: E402
from test_cube_pnp_sparse_observations import shuffled_observations  # noqa: E402
from cube_pnp_prototype import CubePointRef  # noqa: E402


def main() -> None:
    K = camera_matrix(1920, 1080)
    _, rvec, tvec, theta1, theta2 = build_cases()[0]
    refs = [
        CubePointRef("center", 3), CubePointRef("center", 1),
        CubePointRef("corner", 0), CubePointRef("corner", 5),
        CubePointRef("corner", 7), CubePointRef("corner", 3),
    ]
    points = project_oracle(refs, theta1, theta2, rvec, tvec, K)
    centers, corners, center_map, corner_map = shuffled_observations(
        refs, points, np.random.default_rng(42)
    )
    params = np.concatenate([
        rvec.reshape(3), tvec.reshape(3),
        [math.radians(theta1), math.radians(theta2)],
    ])
    analytic = _fixed_mapping_jacobian(
        params, center_map, corner_map, centers, corners, K
    )
    numeric = np.empty_like(analytic)
    step = 1e-6
    for column in range(len(params)):
        plus = params.copy()
        minus = params.copy()
        plus[column] += step
        minus[column] -= step
        numeric[:, column] = (
            _fixed_mapping_residual(plus, center_map, corner_map, centers, corners, K)
            - _fixed_mapping_residual(minus, center_map, corner_map, centers, corners, K)
        ) / (2.0 * step)
    max_abs = float(np.max(np.abs(analytic - numeric)))
    scale = np.maximum(1.0, np.abs(numeric))
    max_relative = float(np.max(np.abs(analytic - numeric) / scale))
    print(f"analytic Jacobian max_abs={max_abs:.3e}, max_scaled={max_relative:.3e}")
    if max_abs > 2e-4 or max_relative > 2e-6:
        raise SystemExit("analytic Jacobian disagrees with central differences")


if __name__ == "__main__":
    main()
