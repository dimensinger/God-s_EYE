"""4+q 稀疏无序观测的假设生成→全根→冗余验证端到端验收。"""

from __future__ import annotations

import os
from pathlib import Path
import sys

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(PROJECT_ROOT))

from core.shared import camera_matrix  # noqa: E402
from cube_pnp_prototype import CubePointRef  # noqa: E402
from cube_pnp_unknown import solve_unknown_correspondence_noiseless  # noqa: E402
from test_cube_pnp_completeness import build_cases, project_oracle  # noqa: E402
from test_cube_pnp_sparse_observations import shuffled_observations  # noqa: E402


def main() -> None:
    extra_count = int(os.environ.get("CUBE_PNP_EXTRA_COUNT", "1"))
    if extra_count not in (1, 2, 3):
        raise SystemExit("CUBE_PNP_EXTRA_COUNT must be 1, 2 or 3")
    K = camera_matrix(1920, 1080)
    _, rvec, tvec, theta1, theta2 = build_cases()[0]
    base = [
        CubePointRef("center", 3),
        CubePointRef("corner", 0),
        CubePointRef("corner", 5),
        CubePointRef("corner", 7),
    ]
    extras = [
        CubePointRef("center", 1),
        CubePointRef("center", 5),
        CubePointRef("corner", 3),
    ]
    refs = base + extras[:extra_count]
    points = project_oracle(refs, theta1, theta2, rvec, tvec, K)
    centers, corners, center_gt, corner_gt = shuffled_observations(
        refs, points, np.random.default_rng(9100 + extra_count)
    )
    report = solve_unknown_correspondence_noiseless(
        centers,
        corners,
        K,
        max_screen_hypotheses=16,
        max_root_hypotheses=8,
        generator_kwargs={
            "max_raw_mappings": 256,
            "max_polished_hypotheses": 128,
        },
        all_roots_kwargs={
            "julia_bin": Path(os.environ.get("CUBE_PNP_JULIA_BIN", "julia")),
            "julia_project": Path(os.environ["CUBE_PNP_JULIA_PROJECT"]),
            "julia_depot": Path(os.environ["CUBE_PNP_JULIA_DEPOT"]),
        },
    )
    gt = [
        candidate
        for candidate in report.solutions
        if np.array_equal(candidate.validation.center_map, center_gt)
        and np.array_equal(candidate.validation.corner_map, corner_gt)
        and abs(candidate.solution.theta1_deg - theta1) < 1e-5
        and abs(candidate.solution.theta2_deg - theta2) < 1e-5
    ]
    print(
        f"4+{extra_count}: generated={report.generated_candidate_count}, "
        f"mappings={report.distinct_hypothesis_count}, "
        f"screened={report.screened_hypothesis_count}, "
        f"root_confirmed={report.root_hypothesis_count}, "
        f"final_solutions={len(report.solutions)}, GT={bool(gt)}"
    )
    for index, candidate in enumerate(report.solutions):
        print(
            f"solution[{index}]: rms={candidate.validation.rms_px:.3e}px, "
            f"max={candidate.validation.max_px:.3e}px, "
            f"theta=({candidate.solution.theta1_deg:.6f},"
            f"{candidate.solution.theta2_deg:.6f})"
        )
    if any(item.stats.paths_failed != 0 for item in report.all_root_reports):
        raise SystemExit("an all-root confirmation left failed paths")
    if not gt:
        raise SystemExit("GT is absent from the final sparse-observation candidate set")


if __name__ == "__main__":
    main()
