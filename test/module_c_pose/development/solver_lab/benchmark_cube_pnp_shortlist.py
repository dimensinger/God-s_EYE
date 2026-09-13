"""测量无 LM 对应筛选中 GT 轨道的排名与耗时。"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(PROJECT_ROOT))

from core.shared import camera_matrix  # noqa: E402
from benchmark_cube_pnp_unknown import (  # noqa: E402
    IMG_H,
    IMG_W,
    build_cases,
    strongest_visible_base,
    visible_refs,
)
from cube_pnp_unknown import generate_discrete_correspondence_hypotheses  # noqa: E402
from cube_pnp_symmetry import canonical_mapping_key  # noqa: E402
from test_cube_pnp_completeness import project_oracle  # noqa: E402
from test_cube_pnp_completeness import random_rvec  # noqa: E402
from test_cube_pnp_sparse_observations import shuffled_observations  # noqa: E402


TOP_K_VALUES = (1, 2, 4, 8, 16, 32, 64, 128, 256)


def _draw_curve(recalls: dict[int, int], case_count: int, output: Path) -> None:
    width, height = 1000, 620
    image = np.full((height, width, 3), 248, dtype=np.uint8)
    left, right, top, bottom = 90, 45, 55, 80
    cv2.line(image, (left, height - bottom), (width - right, height - bottom), (50, 50, 50), 2)
    cv2.line(image, (left, top), (left, height - bottom), (50, 50, 50), 2)
    xs = np.linspace(left, width - right, len(TOP_K_VALUES))
    points = []
    for x, k in zip(xs, TOP_K_VALUES):
        rate = recalls[k] / case_count
        y = top + (1.0 - rate) * (height - top - bottom)
        points.append((int(x), int(y)))
        cv2.putText(image, str(k), (int(x) - 12, height - bottom + 32),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (40, 40, 40), 1, cv2.LINE_AA)
        cv2.putText(image, f"{recalls[k]}/{case_count}", (int(x) - 24, int(y) - 12),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.48, (30, 90, 160), 1, cv2.LINE_AA)
    cv2.polylines(image, [np.asarray(points, dtype=np.int32)], False, (220, 110, 20), 3, cv2.LINE_AA)
    for point in points:
        cv2.circle(image, point, 5, (220, 110, 20), -1, cv2.LINE_AA)
    cv2.putText(image, "GT orbit recall vs raw shortlist size (no LM)", (left, 32),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (25, 25, 25), 2, cv2.LINE_AA)
    cv2.putText(image, "shortlist size", (width // 2 - 65, height - 20),
                cv2.FONT_HERSHEY_SIMPLEX, 0.62, (40, 40, 40), 1, cv2.LINE_AA)
    cv2.imwrite(str(output), image)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cases", type=int, default=20)
    parser.add_argument("--random-cases", type=int, default=0)
    parser.add_argument(
        "--theta-grid",
        default="-40,0,40",
        help="comma-separated theta proxy values in degrees",
    )
    parser.add_argument(
        "--theta-pairs",
        default=None,
        help="optional comma-separated theta1:theta2 proxy pairs",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(__file__).resolve().parent / "output" / "cube_pnp_shortlist20",
    )
    args = parser.parse_args()
    theta_grid = tuple(float(value) for value in args.theta_grid.split(","))
    if not theta_grid:
        raise SystemExit("theta grid must not be empty")
    theta_pairs = None
    if args.theta_pairs is not None:
        theta_pairs = tuple(
            tuple(float(value) for value in pair.split(":"))
            for pair in args.theta_pairs.split(",")
        )
        if not theta_pairs or any(len(pair) != 2 for pair in theta_pairs):
            raise SystemExit("theta pairs must use theta1:theta2 comma-separated format")
    cases = build_cases()
    if args.random_cases:
        pose_rng = np.random.default_rng(20260910)
        cases = []
        for index in range(args.random_cases):
            cases.append((
                f"fresh_{index:03d}",
                random_rvec(pose_rng),
                np.array([
                    [pose_rng.uniform(-1.2, 1.2)],
                    [pose_rng.uniform(-0.8, 0.8)],
                    [pose_rng.uniform(10.0, 20.0)],
                ]),
                float(pose_rng.uniform(-44.0, 44.0)),
                float(pose_rng.uniform(-44.0, 44.0)),
            ))
        args.cases = args.random_cases
    if args.cases > len(cases):
        raise SystemExit(f"requested {args.cases} cases, only {len(cases)} are defined")
    args.output.mkdir(parents=True, exist_ok=True)
    K = camera_matrix(IMG_W, IMG_H)
    records = []

    for index, (label, rvec, tvec, theta1, theta2) in enumerate(cases[:args.cases]):
        visible = visible_refs(rvec)
        base = strongest_visible_base(visible, rvec, tvec, theta1, theta2, K)
        remaining = [ref for ref in visible if ref not in base]
        rng = np.random.default_rng(31000 + index)
        rng.shuffle(remaining)
        extra_count = 1 + index % 3
        refs = base + remaining[:extra_count]
        points = project_oracle(refs, theta1, theta2, rvec, tvec, K)
        centers, corners, center_gt, corner_gt = shuffled_observations(refs, points, rng)

        started = time.perf_counter()
        hypotheses, generated_count = generate_discrete_correspondence_hypotheses(
            centers,
            corners,
            K,
            theta_grid_deg=theta_grid,
            theta_pairs_deg=theta_pairs,
            max_raw_mappings=256,
            max_polished_hypotheses=256,
            polish_hypotheses=False,
        )
        elapsed = time.perf_counter() - started
        gt_key = canonical_mapping_key(center_gt, corner_gt)
        rank = next(
            (
                rank
                for rank, hypothesis in enumerate(hypotheses, start=1)
                if canonical_mapping_key(hypothesis.center_map, hypothesis.corner_map) == gt_key
            ),
            None,
        )
        records.append({
            "index": index,
            "label": label,
            "extra_count": extra_count,
            "generated_candidates": generated_count,
            "raw_mappings": len(hypotheses),
            "gt_orbit_rank": rank,
            "elapsed_s": elapsed,
        })
        print(
            f"[{index + 1:02d}/{args.cases}] {label:<14} 4+{extra_count} "
            f"raw={generated_count:<6} maps={len(hypotheses):<3} "
            f"GT_rank={rank!s:<4} time={elapsed:.3f}s",
            flush=True,
        )

    recalls = {
        k: sum(item["gt_orbit_rank"] is not None and item["gt_orbit_rank"] <= k for item in records)
        for k in TOP_K_VALUES
    }
    elapsed = np.asarray([item["elapsed_s"] for item in records])
    summary = {
        "schema": 1,
        "case_count": len(records),
        "polish_hypotheses": False,
        "theta_grid_deg": theta_grid,
        "theta_pairs_deg": theta_pairs,
        "top_k_recall": {str(k): recalls[k] for k in TOP_K_VALUES},
        "mean_elapsed_s": float(elapsed.mean()),
        "median_elapsed_s": float(np.median(elapsed)),
        "p95_elapsed_s": float(np.percentile(elapsed, 95)),
        "records": records,
    }
    with (args.output / "benchmark.json").open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, ensure_ascii=False, indent=2)
    _draw_curve(recalls, len(records), args.output / "recall_curve.png")
    print(json.dumps({key: value for key, value in summary.items() if key != "records"}, indent=2))


if __name__ == "__main__":
    main()
