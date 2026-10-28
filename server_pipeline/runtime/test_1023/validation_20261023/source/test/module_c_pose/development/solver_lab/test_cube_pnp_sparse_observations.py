"""未知对应生成器在 4+1、4+2、4+3 个无噪声观测下的消融。"""

from __future__ import annotations

from pathlib import Path
import sys

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(PROJECT_ROOT))

from core.shared import camera_matrix  # noqa: E402
from cube_pnp_prototype import CubePointRef  # noqa: E402
from cube_pnp_unknown import generate_correspondence_hypotheses  # noqa: E402
from test_cube_pnp_completeness import build_cases, project_oracle  # noqa: E402


def shuffled_observations(
    refs: list[CubePointRef],
    points: np.ndarray,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    center_rows = [i for i, ref in enumerate(refs) if ref.kind == "center"]
    corner_rows = [i for i, ref in enumerate(refs) if ref.kind == "corner"]
    center_order = rng.permutation(len(center_rows))
    corner_order = rng.permutation(len(corner_rows))
    centers = points[np.asarray(center_rows)[center_order]]
    corners = points[np.asarray(corner_rows)[corner_order]]
    center_map = np.asarray([refs[center_rows[i]].index for i in center_order])
    corner_map = np.asarray([refs[corner_rows[i]].index for i in corner_order])
    return centers, corners, center_map, corner_map


def main() -> None:
    K = camera_matrix(1920, 1080)
    _, rvec, tvec, theta1, theta2 = build_cases()[0]
    # 满秩最小集：一个非轴向中心、上下层角点均存在。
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
    failures = []
    for extra_count in (1, 2, 3):
        refs = base + extras[:extra_count]
        points = project_oracle(refs, theta1, theta2, rvec, tvec, K)
        centers, corners, center_gt, corner_gt = shuffled_observations(
            refs, points, np.random.default_rng(9100 + extra_count)
        )
        hypotheses, continuous_count = generate_correspondence_hypotheses(
            centers,
            corners,
            K,
            n_candidates=800,
            top_k=72,
            max_hypotheses=256,
        )
        exact = [
            hypothesis
            for hypothesis in hypotheses
            if np.array_equal(hypothesis.center_map, center_gt)
            and np.array_equal(hypothesis.corner_map, corner_gt)
        ]
        zero_error = [
            hypothesis
            for hypothesis in hypotheses
            if hypothesis.validation.rms_px < 1e-4
            and hypothesis.validation.max_px < 1e-3
        ]
        best = hypotheses[0].validation.rms_px if hypotheses else float("inf")
        exact_rank = next(
            (
                index
                for index, hypothesis in enumerate(hypotheses)
                if np.array_equal(hypothesis.center_map, center_gt)
                and np.array_equal(hypothesis.corner_map, corner_gt)
            ),
            -1,
        )
        exact_rms = exact[0].validation.rms_px if exact else float("inf")
        print(
            f"4+{extra_count}: observations={len(refs)}, continuous={continuous_count}, "
            f"mappings={len(hypotheses)}, zero_error={len(zero_error)}, "
            f"best_rms={best:.3e}px, exact_GT_mapping={bool(exact)}, "
            f"GT_rank={exact_rank}, GT_seed_rms={exact_rms:.3e}px"
        )
        if not exact:
            failures.append(f"4+{extra_count}")

    if failures:
        raise SystemExit(f"GT mapping recall failed: {', '.join(failures)}")
    print("GT mapping recall: 3/3 sparse-observation levels passed")


if __name__ == "__main__":
    main()
