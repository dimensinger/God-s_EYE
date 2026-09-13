"""生成 2+2/1+3 方程子集，并调用同伦探针测量消元规模。"""

from __future__ import annotations

import argparse
from pathlib import Path
import subprocess
import sys
import tempfile

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(PROJECT_ROOT))

from core.shared import camera_matrix  # noqa: E402
from cube_2x2_polynomial import (  # noqa: E402
    build_corner_quotient_system,
    quotient_corner_points,
    quotient_pose,
)
from cube_pnp_prototype import CubePointRef  # noqa: E402
from test_cube_pnp_completeness import build_cases, random_rvec  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--julia-bin", type=Path, required=True)
    parser.add_argument("--julia-project", type=Path, required=True)
    parser.add_argument("--julia-depot", type=Path, required=True)
    parser.add_argument("--random-cases", type=int, default=0)
    args = parser.parse_args()

    K = camera_matrix(1920, 1080)
    layouts = {"2p2": (0, 2, 5, 7), "1p3": (0, 4, 5, 7)}
    if args.random_cases:
        rng = np.random.default_rng(20260910)
        cases = [
            (
                f"random_{index:02d}",
                random_rvec(rng),
                np.array([[rng.uniform(-1.0, 1.0)], [rng.uniform(-0.8, 0.8)], [rng.uniform(10.0, 18.0)]]),
                float(rng.uniform(-44.0, 44.0)),
                float(rng.uniform(-44.0, 44.0)),
            )
            for index in range(args.random_cases)
        ]
    else:
        cases = [build_cases()[0]]
    with tempfile.TemporaryDirectory(prefix="cube_2x2_probe_") as tmp:
        paths = []
        for label, rvec, tvec, theta1, theta2 in cases:
            quotient_rvec = quotient_pose(rvec, theta1)
            for layout, indices in layouts.items():
                refs = tuple(CubePointRef("corner", index) for index in indices)
                points = quotient_corner_points(refs, theta1 + theta2)
                image_points, _ = cv2.projectPoints(points, quotient_rvec, tvec, K, None)
                system = build_corner_quotient_system(
                    image_points.reshape(-1, 2), refs, K
                )
                path = Path(tmp) / f"{label}_{layout}_full.txt"
                system.write_sparse_text(path)
                paths.append(path)

        script = Path(__file__).with_name("cube_2x2_homotopy_probe.jl")
        env = dict(**__import__("os").environ)
        env["JULIA_DEPOT_PATH"] = str(args.julia_depot)
        if args.random_cases:
            env["CUBE_2X2_OMIT_ONLY"] = "1"
        completed = subprocess.run(
            [
                str(args.julia_bin),
                f"--project={args.julia_project}",
                str(script),
                *(str(path) for path in paths),
            ],
            cwd=PROJECT_ROOT,
            env=env,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            check=False,
        )
        print(completed.stdout)
        if completed.returncode != 0:
            raise SystemExit(completed.returncode)


if __name__ == "__main__":
    main()
