"""四点固定对应 Cube-PnP 稀疏同伦后端的单例验收。"""

from __future__ import annotations

import math
import os
from pathlib import Path
import sys

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(PROJECT_ROOT))

from core.shared import camera_matrix  # noqa: E402
from cube_pnp_all_roots import (  # noqa: E402
    DegenerateConfigurationError,
    solve_all_roots,
    structural_degeneracy_reason,
)
from cube_pnp_polynomial import build_four_point_system  # noqa: E402
from cube_pnp_prototype import CubePointRef, model_points  # noqa: E402


def compose_rvec(rx_deg: float, ry_deg: float, rz_deg: float) -> np.ndarray:
    Rx, _ = cv2.Rodrigues(np.array([math.radians(rx_deg), 0.0, 0.0]))
    Ry, _ = cv2.Rodrigues(np.array([0.0, math.radians(ry_deg), 0.0]))
    Rz, _ = cv2.Rodrigues(np.array([0.0, 0.0, math.radians(rz_deg)]))
    rvec, _ = cv2.Rodrigues(Rz @ Ry @ Rx)
    return rvec.reshape(3, 1)


def main() -> None:
    julia_bin = Path(os.environ.get("CUBE_PNP_JULIA_BIN", "julia"))
    julia_project = Path(os.environ["CUBE_PNP_JULIA_PROJECT"])
    julia_depot = Path(os.environ["CUBE_PNP_JULIA_DEPOT"])

    K = camera_matrix(1920, 1080)
    refs = [
        CubePointRef("center", 3),
        CubePointRef("corner", 0),
        CubePointRef("corner", 5),
        CubePointRef("corner", 7),
    ]
    theta1_gt, theta2_gt = 22.0, -15.0
    rvec_gt = compose_rvec(-52.0, -31.0, 8.0)
    tvec_gt = np.array([[0.4], [-0.3], [14.0]])
    object_points = model_points(refs, theta1_gt, theta2_gt)
    image_points, _ = cv2.projectPoints(object_points, rvec_gt, tvec_gt, K, None)
    image_points = image_points.reshape(-1, 2)

    system = build_four_point_system(image_points, refs, K)
    report = solve_all_roots(
        system,
        image_points,
        refs,
        K,
        julia_bin=julia_bin,
        julia_project=julia_project,
        julia_depot=julia_depot,
    )
    matches = [
        solution
        for solution in report.physical_solutions
        if abs(solution.theta1_deg - theta1_gt) < 1e-5
        and abs(solution.theta2_deg - theta2_gt) < 1e-5
    ]

    print(f"paths tracked: {report.stats.paths_tracked}")
    print(f"backend attempts: {report.backend_attempts}")
    print(f"failed / infinity: {report.stats.paths_failed} / {report.stats.paths_at_infinity}")
    print(f"singular / nonsingular: {report.stats.singular_roots} / {report.stats.nonsingular_roots}")
    print(f"reported / distinct complex: {len(report.complex_roots)} / {len(report.distinct_complex_roots)}")
    print(f"real / positive depth / physical: {len(report.real_roots)} / {len(report.positive_depth_roots)} / {len(report.physical_solutions)}")
    for index, solution in enumerate(report.physical_solutions):
        print(
            f"physical[{index}]: theta=({solution.theta1_deg:.9f}, "
            f"{solution.theta2_deg:.9f}), eq={solution.equation_max_abs:.3e}, "
            f"align={solution.alignment_rms:.3e}, reproj={solution.reprojection_rms_px:.3e}px"
        )
    print(f"GT contained: {bool(matches)}")

    if report.stats.paths_failed != 0:
        raise SystemExit("homotopy backend has failed paths")
    if not matches:
        raise SystemExit("ground truth is absent from the physical root set")
    if any(solution.equation_max_abs >= 1e-8 for solution in report.physical_solutions):
        raise SystemExit("a physical root violates the polynomial residual threshold")
    if any(solution.reprojection_rms_px >= 1e-4 for solution in report.physical_solutions):
        raise SystemExit("a physical root violates the reprojection threshold")

    degenerate_refs = [
        CubePointRef("corner", 0),
        CubePointRef("corner", 1),
        CubePointRef("corner", 5),
        CubePointRef("corner", 7),
    ]
    reason = structural_degeneracy_reason(degenerate_refs)
    print(f"known-degenerate quartet rejected: {reason}")
    if reason is None:
        raise SystemExit("pure-corner gauge degeneracy was not detected")
    try:
        solve_all_roots(
            system,
            image_points,
            degenerate_refs,
            K,
            julia_bin=julia_bin,
            julia_project=julia_project,
            julia_depot=julia_depot,
        )
    except DegenerateConfigurationError:
        pass
    else:
        raise SystemExit("degenerate quartet was passed to the zero-dimensional backend")


if __name__ == "__main__":
    main()
