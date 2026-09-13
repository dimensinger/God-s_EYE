"""阶段 A/B：无噪声固定对应二步法的全根召回与耗时基准。"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys
import time

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(PROJECT_ROOT))

from core.shared import CENTERS_3D, camera_matrix  # noqa: E402
from cube_2x2_all_roots import solve_all_quotient_roots_batch  # noqa: E402
from cube_2x2_polynomial import (  # noqa: E402
    build_corner_quotient_system,
    quotient_corner_points,
    quotient_pose,
    split_layer_angles_from_center,
)
from cube_pnp_prototype import model_points  # noqa: E402
from cube_pnp_staged_fixtures import (  # noqa: E402
    FIXTURE_PROTOCOL,
    FIXTURE_SEED,
    generate_staged_fixtures,
)


def _rotation_error_deg(a: np.ndarray, b: np.ndarray) -> float:
    ra, _ = cv2.Rodrigues(np.asarray(a).reshape(3, 1))
    rb, _ = cv2.Rodrigues(np.asarray(b).reshape(3, 1))
    cosine = np.clip((np.trace(ra @ rb.T) - 1.0) / 2.0, -1.0, 1.0)
    return math.degrees(math.acos(float(cosine)))


def _angle_error_deg(a: float, b: float) -> float:
    return abs((a - b + 180.0) % 360.0 - 180.0)


def _rz(angle_deg: float) -> np.ndarray:
    angle = math.radians(angle_deg)
    c, s = math.cos(angle), math.sin(angle)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cases", type=int, default=20)
    parser.add_argument("--julia-bin", type=Path, required=True)
    parser.add_argument("--julia-project", type=Path, required=True)
    parser.add_argument("--julia-depot", type=Path, required=True)
    parser.add_argument("--json-output", type=Path)
    args = parser.parse_args()

    fixtures = generate_staged_fixtures(args.cases)
    K = camera_matrix(1920, 1080)
    systems = []
    observations = []
    for fixture in fixtures:
        points = model_points(
            fixture.corner_refs, fixture.theta1_deg, fixture.theta2_deg
        )
        pixels, _ = cv2.projectPoints(points, fixture.rvec, fixture.tvec, K, None)
        pixels = pixels.reshape(-1, 2)
        systems.append(build_corner_quotient_system(pixels, fixture.corner_refs, K))
        observations.append(pixels)

    wall_start = time.perf_counter()
    reports = solve_all_quotient_roots_batch(
        systems,
        observations,
        [fixture.corner_refs for fixture in fixtures],
        K,
        julia_bin=args.julia_bin,
        julia_project=args.julia_project,
        julia_depot=args.julia_depot,
    )
    wall_seconds = time.perf_counter() - wall_start

    records = []
    quotient_recalled = 0
    full_recalled = 0
    for fixture_index, (fixture, report) in enumerate(zip(fixtures, reports)):
        phi_gt = fixture.theta1_deg + fixture.theta2_deg
        quotient_gt = quotient_pose(fixture.rvec, fixture.theta1_deg)
        quotient_matches = []
        full_matches = []
        center_point = CENTERS_3D[[fixture.center_ref.index]]
        center_pixel, _ = cv2.projectPoints(
            center_point, fixture.rvec, fixture.tvec, K, None
        )
        for solution in report.physical_solutions:
            q_rotation_error = _rotation_error_deg(
                solution.quotient_rvec, quotient_gt
            )
            q_translation_error = float(np.linalg.norm(solution.tvec - fixture.tvec))
            q_phi_error = _angle_error_deg(solution.phi_deg, phi_gt)
            if max(q_rotation_error, q_translation_error, q_phi_error) < 1e-4:
                quotient_matches.append(solution)
            split = split_layer_angles_from_center(
                center_pixel.reshape(2),
                fixture.center_ref.index,
                K,
                solution.quotient_rvec,
                solution.tvec,
                solution.phi_deg,
            )
            if split.circle_residual > 1e-6:
                continue
            if not (-45.0 - 1e-7 <= split.theta1_deg <= 45.0 + 1e-7):
                continue
            if not (-45.0 - 1e-7 <= split.theta2_deg <= 45.0 + 1e-7):
                continue
            quotient_rotation, _ = cv2.Rodrigues(solution.quotient_rvec)
            recovered_rotation = quotient_rotation @ _rz(split.theta1_deg)
            recovered_rvec, _ = cv2.Rodrigues(recovered_rotation)
            refs = (fixture.center_ref,) + fixture.corner_refs
            projected, _ = cv2.projectPoints(
                model_points(refs, split.theta1_deg, split.theta2_deg),
                recovered_rvec,
                solution.tvec,
                K,
                None,
            )
            observed = np.vstack([
                center_pixel.reshape(1, 2), observations[fixture_index]
            ])
            reprojection_rms = float(np.sqrt(np.mean(np.sum(
                (projected.reshape(-1, 2) - observed) ** 2, axis=1
            ))))
            errors = (
                _rotation_error_deg(recovered_rvec, fixture.rvec),
                float(np.linalg.norm(solution.tvec - fixture.tvec)),
                _angle_error_deg(split.theta1_deg, fixture.theta1_deg),
                _angle_error_deg(split.theta2_deg, fixture.theta2_deg),
            )
            if max(*errors, reprojection_rms) < 1e-4:
                full_matches.append(errors)
        q_ok = bool(quotient_matches)
        full_ok = bool(full_matches)
        quotient_recalled += int(q_ok)
        full_recalled += int(full_ok)
        records.append({
            "label": fixture.label,
            "category": fixture.category,
            "layout": [ref.index for ref in fixture.corner_refs],
            "theta1_deg": fixture.theta1_deg,
            "theta2_deg": fixture.theta2_deg,
            "paths": report.stats.paths_tracked,
            "failed_paths": report.stats.paths_failed,
            "complex_roots": len(report.complex_roots),
            "real_roots": len(report.real_roots),
            "positive_roots": len(report.positive_depth_roots),
            "physical_quotient_solutions": len(report.physical_solutions),
            "quotient_recalled": q_ok,
            "full_recalled": full_ok,
            "homotopy_seconds": report.stats.elapsed_seconds,
        })
        print(
            f"{fixture.label:20s} layout={records[-1]['layout']} "
            f"roots={len(report.complex_roots):2d}->{len(report.real_roots):2d}->"
            f"{len(report.physical_solutions):2d} quotient={q_ok} full={full_ok}"
        )

    homotopy_ms = np.asarray([
        report.stats.elapsed_seconds * 1000.0 for report in reports
    ])
    warm_ms = homotopy_ms[min(3, len(homotopy_ms)):]
    summary = {
        "protocol": FIXTURE_PROTOCOL,
        "seed": FIXTURE_SEED,
        "cases": len(fixtures),
        "quotient_recalled": quotient_recalled,
        "full_recalled": full_recalled,
        "all_paths_complete": all(r.stats.paths_failed == 0 for r in reports),
        "backend_homotopy_seconds": float(sum(r.stats.elapsed_seconds for r in reports)),
        "batch_wall_seconds": wall_seconds,
        "homotopy_p50_ms": float(np.median(homotopy_ms)),
        "homotopy_p95_ms": float(np.percentile(homotopy_ms, 95)),
        "warm_after_three_p50_ms": (
            float(np.median(warm_ms)) if len(warm_ms) else None
        ),
        "warm_after_three_p95_ms": (
            float(np.percentile(warm_ms, 95)) if len(warm_ms) else None
        ),
    }
    print(json.dumps(summary, indent=2))
    if args.json_output is not None:
        args.json_output.parent.mkdir(parents=True, exist_ok=True)
        args.json_output.write_text(
            json.dumps({"summary": summary, "records": records}, indent=2) + "\n",
            encoding="utf-8",
        )
    if quotient_recalled != len(fixtures) or full_recalled != len(fixtures):
        raise SystemExit("staged reference solver failed the initial recall gate")
    if not summary["all_paths_complete"]:
        raise SystemExit("homotopy backend left failed paths")


if __name__ == "__main__":
    main()
