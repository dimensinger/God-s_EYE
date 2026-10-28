"""对 top-k 固定对应系统测量单进程 start-target 同伦耗时。"""

from __future__ import annotations

import argparse
from pathlib import Path
import subprocess
import sys
import tempfile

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
from cube_pnp_polynomial import build_four_point_system  # noqa: E402
from cube_pnp_unknown import (  # noqa: E402
    generate_discrete_correspondence_hypotheses,
    select_minimal_quartet,
)
from test_cube_pnp_completeness import project_oracle  # noqa: E402
from test_cube_pnp_sparse_observations import shuffled_observations  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--case", type=int, default=0)
    parser.add_argument("--top-k", type=int, default=8)
    parser.add_argument("--julia-bin", type=Path, required=True)
    parser.add_argument("--julia-project", type=Path, required=True)
    parser.add_argument("--julia-depot", type=Path, required=True)
    args = parser.parse_args()

    label, rvec, tvec, theta1, theta2 = build_cases()[args.case]
    K = camera_matrix(IMG_W, IMG_H)
    visible = visible_refs(rvec)
    base = strongest_visible_base(visible, rvec, tvec, theta1, theta2, K)
    remaining = [ref for ref in visible if ref not in base]
    rng = np.random.default_rng(31000 + args.case)
    rng.shuffle(remaining)
    extra_count = 1 + args.case % 3
    refs = base + remaining[:extra_count]
    points = project_oracle(refs, theta1, theta2, rvec, tvec, K)
    centers, corners, _, _ = shuffled_observations(refs, points, rng)
    hypotheses, _ = generate_discrete_correspondence_hypotheses(
        centers,
        corners,
        K,
        theta_pairs_deg=((-30.0, -30.0), (0.0, 0.0), (30.0, 30.0)),
        max_raw_mappings=256,
        max_polished_hypotheses=args.top_k,
        polish_hypotheses=False,
    )

    with tempfile.TemporaryDirectory(prefix="cube_pnp_batch_") as tmp:
        paths = []
        for index, hypothesis in enumerate(hypotheses):
            quartet = select_minimal_quartet(hypothesis, centers, corners, K)
            if quartet is None:
                continue
            system = build_four_point_system(quartet.image_points, quartet.refs, K)
            path = Path(tmp) / f"system_{index:02d}.txt"
            system.write_sparse_text(path)
            paths.append(path)
        if len(paths) < 2:
            raise SystemExit("need at least two non-degenerate shortlist systems")
        script = Path(__file__).with_name("cube_pnp_homotopy_batch.jl")
        env = dict(**__import__("os").environ)
        env["JULIA_DEPOT_PATH"] = str(args.julia_depot)
        command = [
            str(args.julia_bin),
            f"--project={args.julia_project}",
            str(script),
            *(str(path) for path in paths),
        ]
        completed = subprocess.run(
            command,
            cwd=PROJECT_ROOT,
            env=env,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            check=False,
        )
        print(f"case={label} shortlist_systems={len(paths)}")
        print(completed.stdout)
        if completed.returncode != 0:
            raise SystemExit(completed.returncode)


if __name__ == "__main__":
    main()
