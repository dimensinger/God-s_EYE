"""验证八阶 D4 正是规范 z 轴模型的观测不变对称。"""

from __future__ import annotations

from pathlib import Path
import sys

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(PROJECT_ROOT))

from core.shared import camera_matrix  # noqa: E402
from cube_pnp_prototype import model_points  # noqa: E402
from cube_pnp_symmetry import CUBE_Z_SYMMETRIES  # noqa: E402
from cube_pnp_unknown import validate_pose_with_all_points  # noqa: E402
from test_cube_pnp_completeness import build_cases, project_oracle, visible_refs  # noqa: E402


def main() -> None:
    K = camera_matrix(1920, 1080)
    _, rvec, tvec, theta1, theta2 = build_cases()[0]
    refs = visible_refs(rvec)
    points = project_oracle(refs, theta1, theta2, rvec, tvec, K)
    center_rows = [i for i, ref in enumerate(refs) if ref.kind == "center"]
    corner_rows = [i for i, ref in enumerate(refs) if ref.kind == "corner"]
    centers = points[center_rows]
    corners = points[corner_rows]
    center_gt = np.asarray([refs[i].index for i in center_rows])
    corner_gt = np.asarray([refs[i].index for i in corner_rows])

    keys = set()
    matrices = [symmetry.matrix for symmetry in CUBE_Z_SYMMETRIES]
    if any(abs(np.linalg.det(matrix) - 1.0) > 1e-12 for matrix in matrices):
        raise SystemExit("symmetry list contains an improper rotation")
    for left in matrices:
        for right in matrices:
            product = left @ right
            if min(np.linalg.norm(product - member) for member in matrices) > 1e-12:
                raise SystemExit("the eight transformations are not closed")
    generator_r = CUBE_Z_SYMMETRIES[1].matrix
    generator_s = CUBE_Z_SYMMETRIES[4].matrix
    identity = np.eye(3)
    if np.linalg.norm(np.linalg.matrix_power(generator_r, 4) - identity) > 1e-12:
        raise SystemExit("D4 relation r^4=e failed")
    if np.linalg.norm(generator_s @ generator_s - identity) > 1e-12:
        raise SystemExit("D4 relation s^2=e failed")
    if np.linalg.norm(generator_s @ generator_r @ generator_s - generator_r.T) > 1e-12:
        raise SystemExit("D4 relation srs=r^-1 failed")
    for symmetry in CUBE_Z_SYMMETRIES:
        transformed_rvec, transformed_tvec = symmetry.transform_pose(rvec, tvec)
        transformed_theta = symmetry.transform_thetas(theta1, theta2)
        expected_centers, expected_corners = symmetry.transform_maps(
            center_gt, corner_gt
        )
        validation = validate_pose_with_all_points(
            centers,
            corners,
            K,
            transformed_rvec,
            transformed_tvec,
            *transformed_theta,
        )
        if validation is None:
            raise SystemExit(f"{symmetry.name}: transformed pose became invalid")
        map_key = (
            tuple(validation.center_map.tolist()),
            tuple(validation.corner_map.tolist()),
        )
        keys.add(map_key)
        map_ok = (
            np.array_equal(validation.center_map, expected_centers)
            and np.array_equal(validation.corner_map, expected_corners)
        )

        # 直接验证动态模型的等变关系 X_{g(i)}(theta') = G X_i(theta)。
        transformed_refs = []
        for ref in refs:
            permutation = (
                symmetry.center_permutation
                if ref.kind == "center" else symmetry.corner_permutation
            )
            transformed_refs.append(type(ref)(ref.kind, int(permutation[ref.index])))
        lhs = model_points(transformed_refs, *transformed_theta)
        rhs = model_points(refs, theta1, theta2) @ symmetry.matrix.T
        equivariance_error = float(np.max(np.abs(lhs - rhs)))
        print(
            f"{symmetry.name:<10} swap={symmetry.swaps_layers} "
            f"theta=({transformed_theta[0]:.1f},{transformed_theta[1]:.1f}) "
            f"rms={validation.rms_px:.3e}px map={map_ok} "
            f"equivariance={equivariance_error:.3e}"
        )
        if validation.rms_px > 1e-9 or not map_ok or equivariance_error > 1e-12:
            raise SystemExit(f"{symmetry.name}: symmetry identity failed")

    print(
        f"group order: {len(CUBE_Z_SYMMETRIES)}, "
        f"distinct observation maps: {len(keys)}, D4 relations: passed"
    )
    if len(CUBE_Z_SYMMETRIES) != 8 or len(keys) != 8:
        raise SystemExit("expected an eight-element free orbit")


if __name__ == "__main__":
    main()
