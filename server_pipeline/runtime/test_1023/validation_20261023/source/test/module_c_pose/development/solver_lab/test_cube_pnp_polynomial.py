"""四点 Cube-PnP 二次多项式构造器的回代与雅可比验收。"""

from __future__ import annotations

import math
from pathlib import Path
import sys
import tempfile

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(PROJECT_ROOT))

from core.shared import camera_matrix  # noqa: E402
from cube_pnp_polynomial import build_four_point_system, ground_truth_variables  # noqa: E402
from cube_pnp_prototype import CubePointRef, model_points  # noqa: E402


def compose_rvec(rx_deg: float, ry_deg: float, rz_deg: float) -> np.ndarray:
    Rx, _ = cv2.Rodrigues(np.array([math.radians(rx_deg), 0.0, 0.0]))
    Ry, _ = cv2.Rodrigues(np.array([0.0, math.radians(ry_deg), 0.0]))
    Rz, _ = cv2.Rodrigues(np.array([0.0, 0.0, math.radians(rz_deg)]))
    rvec, _ = cv2.Rodrigues(Rz @ Ry @ Rx)
    return rvec.reshape(3, 1)


def main() -> None:
    K = camera_matrix(1920, 1080)
    refs = [
        CubePointRef("center", 3),
        CubePointRef("corner", 0),
        CubePointRef("corner", 5),
        CubePointRef("corner", 7),
    ]
    theta1, theta2 = 22.0, -15.0
    rvec = compose_rvec(-52.0, -31.0, 8.0)
    tvec = np.array([[0.4], [-0.3], [14.0]])
    object_points = model_points(refs, theta1, theta2)
    points_2d, _ = cv2.projectPoints(object_points, rvec, tvec, K, None)
    points_2d = points_2d.reshape(-1, 2)

    system = build_four_point_system(points_2d, refs, K)
    z_gt = ground_truth_variables(
        points_2d, object_points, K, rvec, tvec, theta1, theta2
    )
    residual = system.evaluate(z_gt)
    jacobian = system.jacobian(z_gt)
    singular_values = np.linalg.svd(jacobian, compute_uv=False)
    rank = int(np.linalg.matrix_rank(jacobian, tol=singular_values[0] * 1e-10))

    symmetry_error = float(np.max(np.abs(system.quadratic - system.quadratic.transpose(0, 2, 1))))
    max_residual = float(np.max(np.abs(residual)))
    print(f"variables: {system.variable_names}")
    print(f"equations: {len(system.constant)}, total-degree bound: {2 ** 8}")
    print(f"quadratic symmetry error: {symmetry_error:.3e}")
    print(f"GT substitution max residual: {max_residual:.3e}")
    print(f"target Jacobian rank at GT: {rank}/8")
    print(f"target Jacobian singular values: {np.array2string(singular_values, precision=4)}")

    with tempfile.TemporaryDirectory(prefix="cube_pnp_poly_") as tmpdir:
        sparse_path = Path(tmpdir) / "system.txt"
        system.write_sparse_text(sparse_path)
        non_comment_lines = [
            line for line in sparse_path.read_text(encoding="utf-8").splitlines()
            if line and not line.startswith("#")
        ]
        print(f"sparse exported terms: {len(non_comment_lines)}")

    if symmetry_error > 1e-14:
        raise SystemExit("quadratic coefficient matrices are not symmetric")
    if max_residual > 1e-10:
        raise SystemExit("ground truth does not satisfy the polynomial system")
    if rank != 8:
        raise SystemExit("selected quartet is not an isolated regular root")
    if not non_comment_lines:
        raise SystemExit("sparse polynomial export is empty")


if __name__ == "__main__":
    main()
