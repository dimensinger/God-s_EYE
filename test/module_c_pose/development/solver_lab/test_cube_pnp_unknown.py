"""未知对应、无噪声 Cube-PnP 的假设生成与冗余点验收。"""

from __future__ import annotations

import os
from pathlib import Path
import sys

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(PROJECT_ROOT))

from core.shared import camera_matrix  # noqa: E402
from cube_pnp_unknown import (  # noqa: E402
    solve_unknown_correspondence_noiseless,
)
from test_cube_pnp_completeness import build_cases, project_oracle, visible_refs  # noqa: E402


def main() -> None:
    K = camera_matrix(1920, 1080)
    label, rvec_gt, tvec_gt, theta1_gt, theta2_gt = build_cases()[0]
    refs = visible_refs(rvec_gt)
    points = project_oracle(refs, theta1_gt, theta2_gt, rvec_gt, tvec_gt, K)
    center_rows = [i for i, ref in enumerate(refs) if ref.kind == "center"]
    corner_rows = [i for i, ref in enumerate(refs) if ref.kind == "corner"]
    rng = np.random.default_rng(8675309)
    center_order = rng.permutation(len(center_rows))
    corner_order = rng.permutation(len(corner_rows))
    centers_2d = points[np.asarray(center_rows)[center_order]]
    corners_2d = points[np.asarray(corner_rows)[corner_order]]
    center_gt_map = np.asarray([refs[center_rows[i]].index for i in center_order])
    corner_gt_map = np.asarray([refs[corner_rows[i]].index for i in corner_order])

    report = solve_unknown_correspondence_noiseless(
        centers_2d,
        corners_2d,
        K,
        generator_mode="coarse",
        generator_kwargs={"n_candidates": 600, "top_k": 48},
        all_roots_kwargs={
            "julia_bin": Path(os.environ.get("CUBE_PNP_JULIA_BIN", "julia")),
            "julia_project": Path(os.environ["CUBE_PNP_JULIA_PROJECT"]),
            "julia_depot": Path(os.environ["CUBE_PNP_JULIA_DEPOT"]),
        },
    )
    hypotheses = report.hypotheses
    exact_mapping = [
        hypothesis
        for hypothesis in hypotheses
        if np.array_equal(hypothesis.center_map, center_gt_map)
        and np.array_equal(hypothesis.corner_map, corner_gt_map)
    ]
    print(f"case: {label}")
    print(f"generated candidates: {report.generated_candidate_count}")
    print(f"distinct retained mappings: {len(hypotheses)}")
    if not hypotheses:
        raise SystemExit("hypothesis generator returned no mapping")
    print(f"best all-point RMS: {hypotheses[0].validation.rms_px:.6e}px")
    print(f"exact GT correspondence retained: {bool(exact_mapping)}")
    if not exact_mapping:
        raise SystemExit("exact GT correspondence is absent from retained hypotheses")
    gt_roots = [
        candidate
        for candidate in report.solutions
        if np.array_equal(candidate.validation.center_map, center_gt_map)
        and np.array_equal(candidate.validation.corner_map, corner_gt_map)
        and abs(candidate.solution.theta1_deg - theta1_gt) < 1e-5
        and abs(candidate.solution.theta2_deg - theta2_gt) < 1e-5
    ]
    print(f"root-confirmed hypotheses: {report.root_hypothesis_count}")
    print(f"all-point accepted roots: {len(report.solutions)}")
    for index, candidate in enumerate(report.solutions):
        print(
            f"solution[{index}]: rms={candidate.validation.rms_px:.3e}px, "
            f"theta=({candidate.solution.theta1_deg:.6f},"
            f"{candidate.solution.theta2_deg:.6f}), "
            f"centers={candidate.validation.center_map.tolist()}, "
            f"corners={candidate.validation.corner_map.tolist()}"
        )
    print(f"GT root retained after redundant validation: {bool(gt_roots)}")
    if any(item.stats.paths_failed != 0 for item in report.all_root_reports):
        raise SystemExit("all-root backend left failed paths")
    if not gt_roots:
        raise SystemExit("redundant all-point validation removed the GT root")


if __name__ == "__main__":
    main()
