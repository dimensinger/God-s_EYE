"""逐根比较数值 action-matrix 原型与 polyhedral-homotopy oracle。"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

PROJECT_ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(PROJECT_ROOT))

from core.shared import camera_matrix  # noqa: E402
from cube_2x2_action_matrix import solve_action_matrix_full  # noqa: E402
from cube_2x2_all_roots import solve_all_quotient_roots_batch  # noqa: E402
from cube_2x2_polynomial import build_corner_quotient_system  # noqa: E402
from cube_pnp_identity_fixtures import (  # noqa: E402
    IDENTITY_PROTOCOL,
    IDENTITY_SEED,
    generate_identity_fixtures,
)
from cube_pnp_prototype import model_points  # noqa: E402


def _complete_roots(system, roots, tolerance: float = 1e-6) -> np.ndarray:
    return np.asarray([
        root for root in roots
        if float(np.max(np.abs(system.evaluate(root)))) <= tolerance
    ])


def _set_distance(left: np.ndarray, right: np.ndarray) -> tuple[float, float]:
    if len(left) != len(right):
        return float("inf"), float("inf")
    distances = np.empty((len(left), len(right)))
    for i, first in enumerate(left):
        for j, second in enumerate(right):
            scale = 1.0 + max(np.linalg.norm(first), np.linalg.norm(second))
            distances[i, j] = np.linalg.norm(first - second) / scale
    rows, columns = linear_sum_assignment(distances)
    selected = distances[rows, columns]
    return float(np.max(selected)), float(np.sqrt(np.mean(selected ** 2)))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--julia-bin", type=Path, required=True)
    parser.add_argument("--julia-project", type=Path, required=True)
    parser.add_argument("--julia-depot", type=Path, required=True)
    parser.add_argument("--limit", type=int)
    parser.add_argument(
        "--output", type=Path,
        default=Path(__file__).resolve().parent / "output" /
        "cube_2x2_action_oracle",
    )
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    fixtures = generate_identity_fixtures()
    if args.limit is not None:
        fixtures = fixtures[:args.limit]
    K = camera_matrix(800, 720)
    systems, pixels = [], []
    for fixture in fixtures:
        image_points, _ = cv2.projectPoints(
            model_points(
                fixture.corner_refs, fixture.theta1_deg, fixture.theta2_deg
            ),
            fixture.rvec, fixture.tvec, K, None,
        )
        image_points = image_points.reshape(-1, 2)
        pixels.append(image_points)
        systems.append(
            build_corner_quotient_system(image_points, fixture.corner_refs, K)
        )

    oracle_started = time.perf_counter()
    reports = solve_all_quotient_roots_batch(
        systems, pixels, [fixture.corner_refs for fixture in fixtures], K,
        julia_bin=args.julia_bin,
        julia_project=args.julia_project,
        julia_depot=args.julia_depot,
    )
    oracle_wall = time.perf_counter() - oracle_started
    records = []
    action_started = time.perf_counter()
    for index, (fixture, system, report) in enumerate(
        zip(fixtures, systems, reports)
    ):
        result, omitted, _, attempts = solve_action_matrix_full(system)
        action_roots = _complete_roots(system, result.roots)
        oracle_roots = _complete_roots(system, report.complex_roots)
        maximum, rms = _set_distance(action_roots, oracle_roots)
        records.append({
            "index": index,
            "label": fixture.label,
            "distribution": fixture.category,
            "action_complete_roots": len(action_roots),
            "oracle_complete_roots": len(oracle_roots),
            "set_max_relative_error": maximum,
            "set_rms_relative_error": rms,
            "set_equal": maximum < 1e-7,
            "omitted_equation": omitted,
            "subsystem_attempts": attempts,
            "oracle_failed_paths": report.stats.paths_failed,
        })
    action_wall = time.perf_counter() - action_started
    summary = {
        "protocol": IDENTITY_PROTOCOL,
        "seed": IDENTITY_SEED,
        "case_count": len(records),
        "set_equal_count": sum(record["set_equal"] for record in records),
        "action_complete_root_counts": sorted({
            record["action_complete_roots"] for record in records
        }),
        "oracle_complete_root_counts": sorted({
            record["oracle_complete_roots"] for record in records
        }),
        "set_max_relative_error": max(
            record["set_max_relative_error"] for record in records
        ),
        "failed_path_cases": sum(
            record["oracle_failed_paths"] > 0 for record in records
        ),
        "oracle_wall_seconds": oracle_wall,
        "action_wall_seconds": action_wall,
    }
    (args.output / "benchmark.json").write_text(
        json.dumps({"summary": summary, "records": records}, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(summary, indent=2))
    if summary["set_equal_count"] != len(records):
        raise SystemExit("action/oracle root-set gate failed")
    if summary["failed_path_cases"]:
        raise SystemExit("homotopy oracle reported failed paths")


if __name__ == "__main__":
    main()
