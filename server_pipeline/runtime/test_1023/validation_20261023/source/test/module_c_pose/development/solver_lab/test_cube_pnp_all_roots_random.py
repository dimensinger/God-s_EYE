"""四点固定对应 Cube-PnP 全根 oracle 的随机一般位置验收。"""

from __future__ import annotations

import json
import os
from pathlib import Path
import sys
import time

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(PROJECT_ROOT))

from core.shared import camera_matrix  # noqa: E402
from cube_pnp_all_roots import solve_all_roots  # noqa: E402
from cube_pnp_polynomial import build_four_point_system  # noqa: E402
from cube_pnp_prototype import CubePointRef, model_points  # noqa: E402


def main() -> None:
    julia_bin = Path(os.environ.get("CUBE_PNP_JULIA_BIN", "julia"))
    julia_project = Path(os.environ["CUBE_PNP_JULIA_PROJECT"])
    julia_depot = Path(os.environ["CUBE_PNP_JULIA_DEPOT"])
    case_count = int(os.environ.get("CUBE_PNP_RANDOM_CASES", "5"))
    case_start = int(os.environ.get("CUBE_PNP_RANDOM_START", "0"))
    rng = np.random.default_rng(20260909)
    K = camera_matrix(1920, 1080)
    refs = [
        CubePointRef("center", 3),
        CubePointRef("corner", 0),
        CubePointRef("corner", 5),
        CubePointRef("corner", 7),
    ]

    records = []
    all_cases = []
    for case_index in range(case_start + case_count):
        theta_gt = rng.uniform(-40.0, 40.0, size=2)
        axis = rng.normal(size=3)
        axis /= np.linalg.norm(axis)
        rvec_gt = (axis * rng.uniform(0.3, 1.5)).reshape(3, 1)
        tvec_gt = np.array([
            [rng.uniform(-0.8, 0.8)],
            [rng.uniform(-0.6, 0.6)],
            [rng.uniform(11.0, 17.0)],
        ])
        all_cases.append((case_index, theta_gt, rvec_gt, tvec_gt))

    for case_index, theta_gt, rvec_gt, tvec_gt in all_cases[case_start:]:
        object_points = model_points(refs, *theta_gt)
        image_points, _ = cv2.projectPoints(
            object_points, rvec_gt, tvec_gt, K, None
        )
        image_points = image_points.reshape(-1, 2)
        system = build_four_point_system(image_points, refs, K)

        start = time.perf_counter()
        report = solve_all_roots(
            system,
            image_points,
            refs,
            K,
            julia_bin=julia_bin,
            julia_project=julia_project,
            julia_depot=julia_depot,
        )
        elapsed = time.perf_counter() - start
        matches = [
            solution
            for solution in report.physical_solutions
            if np.max(np.abs(np.array([
                solution.theta1_deg,
                solution.theta2_deg,
            ]) - theta_gt)) < 1e-5
        ]
        record = {
            "case": case_index,
            "theta_gt_deg": theta_gt.tolist(),
            "backend_attempts": report.backend_attempts,
            "paths_tracked": report.stats.paths_tracked,
            "paths_failed": report.stats.paths_failed,
            "paths_at_infinity": report.stats.paths_at_infinity,
            "finite_complex_roots": len(report.distinct_complex_roots),
            "real_roots": len(report.real_roots),
            "positive_depth_roots": len(report.positive_depth_roots),
            "physical_roots": len(report.physical_solutions),
            "gt_contained": bool(matches),
            "best_reprojection_rms_px": min(
                solution.reprojection_rms_px
                for solution in report.physical_solutions
            ),
            "elapsed_seconds": elapsed,
        }
        records.append(record)
        print(json.dumps(record, ensure_ascii=False))

        if report.stats.paths_failed != 0:
            raise SystemExit(f"case {case_index} has failed paths")
        if not matches:
            raise SystemExit(f"case {case_index} misses ground truth")
        if any(solution.equation_max_abs >= 1e-8 for solution in report.physical_solutions):
            raise SystemExit(f"case {case_index} violates equation residual threshold")
        if any(solution.reprojection_rms_px >= 1e-4 for solution in report.physical_solutions):
            raise SystemExit(f"case {case_index} violates reprojection threshold")

    finite_counts = {record["finite_complex_roots"] for record in records}
    if len(finite_counts) != 1:
        raise SystemExit(f"finite root count is unstable: {sorted(finite_counts)}")
    print(
        f"accepted {case_count}/{case_count}; finite complex root count "
        f"{next(iter(finite_counts))}; GT recall 100%"
    )


if __name__ == "__main__":
    main()
