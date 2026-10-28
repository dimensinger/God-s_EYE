"""在272种角点身份×离轴中心案例上验证数值 action-matrix 原型。"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import sys
import time

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(PROJECT_ROOT))

from core.shared import camera_matrix  # noqa: E402
from cube_2x2_action_matrix import (  # noqa: E402
    solve_action_matrix_full,
)
from cube_2x2_polynomial import (  # noqa: E402
    build_corner_quotient_system,
    ground_truth_variables,
    quotient_pose,
)
from cube_pnp_identity_fixtures import (  # noqa: E402
    IDENTITY_PROTOCOL,
    IDENTITY_SEED,
    generate_identity_fixtures,
)
from cube_pnp_prototype import model_points  # noqa: E402


def _nearest_error(roots: np.ndarray, target: np.ndarray) -> float:
    scales = 1.0 + np.maximum(
        np.linalg.norm(roots, axis=1), np.linalg.norm(target)
    )
    return float(np.min(np.linalg.norm(roots - target, axis=1) / scales))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int)
    parser.add_argument("--quiet", action="store_true")
    parser.add_argument("--depth-scale", type=float, default=16.0)
    parser.add_argument(
        "--output", type=Path,
        default=Path(__file__).resolve().parent / "output" /
        "cube_2x2_action_matrix",
    )
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    fixtures = generate_identity_fixtures()
    if args.limit is not None:
        fixtures = fixtures[:args.limit]
    K = camera_matrix(800, 720)
    records = []
    for index, fixture in enumerate(fixtures):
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
        started = time.perf_counter()
        result, omitted_equation, angle_sigma_min, attempts = solve_action_matrix_full(
            full, depth_scale=args.depth_scale
        )
        elapsed_ms = (time.perf_counter() - started) * 1000.0
        full_residuals = np.max(
            np.abs(np.asarray([full.evaluate(root) for root in result.roots])), axis=1
        )
        real = np.max(np.abs(result.roots.imag), axis=1) < 1e-7
        complete = full_residuals < 1e-7
        record = {
            "index": index,
            "label": fixture.label,
            "distribution": fixture.category,
            "corner_indices": [ref.index for ref in fixture.corner_refs],
            "center_index": fixture.center_ref.index,
            "omitted_equation": omitted_equation,
            "angle_sigma_min": angle_sigma_min,
            "subsystem_attempts": attempts,
            "elapsed_ms": elapsed_ms,
            "root_count": len(result.roots),
            "square_residual_max": float(np.max(result.residuals)),
            "complete_root_count": int(np.count_nonzero(complete)),
            "complete_real_root_count": int(np.count_nonzero(complete & real)),
            "gt_relative_error": _nearest_error(result.roots, target),
            "gt_recalled": _nearest_error(result.roots, target) < 1e-7,
            "macaulay_rank": result.diagnostics.rank,
            "quotient_dimension": result.diagnostics.quotient_dimension,
            "basis_max_degree": result.diagnostics.basis_max_degree,
            "basis_signature": result.diagnostics.basis_signature,
            "pivot_min_abs": result.diagnostics.pivot_min_abs,
            "pivot_ratio": result.diagnostics.pivot_ratio,
        }
        records.append(record)
        if not args.quiet:
            print(
                f"[{index + 1:03d}/{len(fixtures):03d}] {fixture.label:<24s} "
                f"roots={record['root_count']}/{record['complete_root_count']}/"
                f"{record['complete_real_root_count']} "
                f"gt={record['gt_relative_error']:.2e} "
                f"time={elapsed_ms:.1f}ms "
                f"{'PASS' if record['gt_recalled'] else 'FAIL'}",
                flush=True,
            )

    times = np.asarray([item["elapsed_ms"] for item in records])
    summary = {
        "protocol": IDENTITY_PROTOCOL,
        "seed": IDENTITY_SEED,
        "case_count": len(records),
        "recall_count": sum(item["gt_recalled"] for item in records),
        "root_counts": sorted({item["root_count"] for item in records}),
        "complete_root_counts": sorted(
            {item["complete_root_count"] for item in records}
        ),
        "complete_real_root_counts": sorted(
            {item["complete_real_root_count"] for item in records}
        ),
        "rank_values": sorted({item["macaulay_rank"] for item in records}),
        "quotient_dimensions": sorted(
            {item["quotient_dimension"] for item in records}
        ),
        "basis_max_degrees": sorted(
            {item["basis_max_degree"] for item in records}
        ),
        "basis_signatures": sorted({item["basis_signature"] for item in records}),
        "square_residual_max": max(item["square_residual_max"] for item in records),
        "gt_relative_error_max": max(item["gt_relative_error"] for item in records),
        "pivot_min_abs": min(item["pivot_min_abs"] for item in records),
        "pivot_ratio_max": max(item["pivot_ratio"] for item in records),
        "time_p50_ms": float(np.median(times)),
        "time_p95_ms": float(np.percentile(times, 95)),
        "time_max_ms": float(np.max(times)),
    }
    (args.output / "benchmark.json").write_text(
        json.dumps({"summary": summary, "records": records}, indent=2) + "\n",
        encoding="utf-8",
    )
    with (args.output / "benchmark.csv").open(
        "w", newline="", encoding="utf-8"
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=list(records[0]))
        writer.writeheader()
        for record in records:
            row = dict(record)
            row["corner_indices"] = " ".join(map(str, row["corner_indices"]))
            writer.writerow(row)
    print(json.dumps(summary, indent=2))
    if summary["recall_count"] != len(records):
        raise SystemExit("action-matrix GT recall gate failed")


if __name__ == "__main__":
    main()
