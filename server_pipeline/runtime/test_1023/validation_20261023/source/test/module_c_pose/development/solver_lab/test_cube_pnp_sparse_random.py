"""随机姿态下 4+1/2/3 稀疏无序观测的对应召回测试。"""

from __future__ import annotations

import itertools
import os
from pathlib import Path
import sys

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(PROJECT_ROOT))

from core.shared import CENTERS_3D, camera_matrix  # noqa: E402
from cube_pnp_polynomial import build_four_point_system, ground_truth_variables  # noqa: E402
from cube_pnp_prototype import CubePointRef, model_points  # noqa: E402
from cube_pnp_unknown import (  # noqa: E402
    generate_correspondence_hypotheses,
    generate_discrete_correspondence_hypotheses,
)
from test_cube_pnp_completeness import build_cases, project_oracle, visible_refs  # noqa: E402
from test_cube_pnp_sparse_observations import shuffled_observations  # noqa: E402


def strongest_visible_base(
    refs: list[CubePointRef],
    rvec: np.ndarray,
    tvec: np.ndarray,
    theta1: float,
    theta2: float,
    K: np.ndarray,
) -> list[CubePointRef]:
    centers = [
        ref for ref in refs
        if ref.kind == "center" and np.linalg.norm(CENTERS_3D[ref.index, :2]) > 1e-12
    ]
    corners = [ref for ref in refs if ref.kind == "corner"]
    best: tuple[float, list[CubePointRef]] | None = None
    for center in centers:
        for corner_group in itertools.combinations(corners, 3):
            ids = [ref.index for ref in corner_group]
            if not any(index < 4 for index in ids) or not any(index >= 4 for index in ids):
                continue
            quartet = [center, *corner_group]
            object_points = model_points(quartet, theta1, theta2)
            image_points = project_oracle(quartet, theta1, theta2, rvec, tvec, K)
            system = build_four_point_system(image_points, quartet, K)
            z = ground_truth_variables(
                image_points, object_points, K, rvec, tvec, theta1, theta2
            )
            sigma_min = float(np.linalg.svd(system.jacobian(z), compute_uv=False)[-1])
            if best is None or sigma_min > best[0]:
                best = sigma_min, quartet
    if best is None:
        raise RuntimeError("visible point set has no full-rank minimal quartet")
    return best[1]


def main() -> None:
    K = camera_matrix(1920, 1080)
    failures = []
    case_start = int(os.environ.get("CUBE_PNP_RANDOM_START", "0"))
    case_count = int(os.environ.get("CUBE_PNP_RANDOM_CASES", "6"))
    n_candidates = int(os.environ.get("CUBE_PNP_N_CANDIDATES", "600"))
    top_k = int(os.environ.get("CUBE_PNP_TOP_K", "56"))
    generator_name = os.environ.get("CUBE_PNP_GENERATOR", "discrete")
    discrete_grid_size = int(os.environ.get("CUBE_PNP_GRID_SIZE", "3"))
    cases = build_cases()[6 + case_start:6 + case_start + case_count]
    for local_index, (label, rvec, tvec, theta1, theta2) in enumerate(cases):
        case_index = case_start + local_index
        visible = visible_refs(rvec)
        base = strongest_visible_base(visible, rvec, tvec, theta1, theta2, K)
        remaining = [ref for ref in visible if ref not in base]
        rng = np.random.default_rng(12000 + case_index)
        rng.shuffle(remaining)
        extra_count = 1 + case_index % 3
        refs = base + remaining[:extra_count]
        points = project_oracle(refs, theta1, theta2, rvec, tvec, K)
        centers, corners, center_gt, corner_gt = shuffled_observations(
            refs, points, rng
        )
        if generator_name == "discrete":
            theta_grid = (
                (-40.0, 0.0, 40.0)
                if discrete_grid_size == 3
                else (-40.0, -20.0, 0.0, 20.0, 40.0)
            )
            hypotheses, continuous_count = generate_discrete_correspondence_hypotheses(
                centers,
                corners,
                K,
                theta_grid_deg=theta_grid,
                max_raw_mappings=256,
                max_polished_hypotheses=128,
            )
        else:
            hypotheses, continuous_count = generate_correspondence_hypotheses(
                centers,
                corners,
                K,
                n_candidates=n_candidates,
                top_k=top_k,
                max_hypotheses=256,
            )
        exact_rank = next(
            (
                index
                for index, hypothesis in enumerate(hypotheses)
                if np.array_equal(hypothesis.center_map, center_gt)
                and np.array_equal(hypothesis.corner_map, corner_gt)
            ),
            -1,
        )
        exact_rms = (
            hypotheses[exact_rank].validation.rms_px
            if exact_rank >= 0 else float("inf")
        )
        zero_count = sum(
            hypothesis.validation.rms_px < 1e-4
            and hypothesis.validation.max_px < 1e-3
            for hypothesis in hypotheses
        )
        equivalent_gt = [
            hypothesis
            for hypothesis in hypotheses
            if hypothesis.validation.rms_px < 1e-4
            and hypothesis.validation.max_px < 1e-3
            and (
                max(
                    abs(hypothesis.theta1_deg - theta1),
                    abs(hypothesis.theta2_deg - theta2),
                ) < 1e-3
                or max(
                    abs(hypothesis.theta1_deg - theta2),
                    abs(hypothesis.theta2_deg - theta1),
                ) < 1e-3
            )
        ]
        print(
            f"{label} 4+{extra_count} {generator_name}: candidates={continuous_count}, "
            f"mappings={len(hypotheses)}, zero={zero_count}, "
            f"GT_rank={exact_rank}, GT_rms={exact_rms:.3e}px, "
            f"equivalent_GT={bool(equivalent_gt)}"
        )
        if generator_name == "discrete":
            failed = not equivalent_gt
        else:
            failed = exact_rank < 0 or exact_rms >= 1e-4
        if failed:
            failures.append(label)

    if failures:
        raise SystemExit(f"sparse random GT mapping recall failed: {', '.join(failures)}")
    print(f"random sparse GT mapping recall: {len(cases)}/{len(cases)}")


if __name__ == "__main__":
    main()
