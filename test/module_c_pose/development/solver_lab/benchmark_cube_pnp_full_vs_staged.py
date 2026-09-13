"""阶段 C：原二角 Full 全根集合与二步 Staged 集合的无噪声对照。"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import itertools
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
    split_layer_angles_from_center,
)
from cube_pnp_full_batch import solve_all_full_roots_batch  # noqa: E402
from cube_pnp_polynomial import build_four_point_system  # noqa: E402
from cube_pnp_prototype import CubePointRef, model_points  # noqa: E402
from cube_pnp_staged_fixtures import (  # noqa: E402
    FIXTURE_PROTOCOL,
    FIXTURE_SEED,
    generate_staged_fixtures,
)


@dataclass(frozen=True)
class PoseCandidate:
    rvec: np.ndarray
    tvec: np.ndarray
    theta1_deg: float
    theta2_deg: float
    reprojection_rms_px: float


def _rz(angle_deg: float) -> np.ndarray:
    angle = math.radians(angle_deg)
    c, s = math.cos(angle), math.sin(angle)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def _rotation_error_deg(a: np.ndarray, b: np.ndarray) -> float:
    ra, _ = cv2.Rodrigues(np.asarray(a).reshape(3, 1))
    rb, _ = cv2.Rodrigues(np.asarray(b).reshape(3, 1))
    cosine = np.clip((np.trace(ra @ rb.T) - 1.0) / 2.0, -1.0, 1.0)
    return math.degrees(math.acos(float(cosine)))


def _angle_error_deg(a: float, b: float) -> float:
    return abs((a - b + 180.0) % 360.0 - 180.0)


def _candidate_error(a: PoseCandidate, b: PoseCandidate) -> float:
    return max(
        _rotation_error_deg(a.rvec, b.rvec),
        float(np.linalg.norm(a.tvec - b.tvec)),
        _angle_error_deg(a.theta1_deg, b.theta1_deg),
        _angle_error_deg(a.theta2_deg, b.theta2_deg),
    )


def _reprojection_rms(
    candidate: PoseCandidate,
    refs: tuple[CubePointRef, ...],
    observed: np.ndarray,
    K: np.ndarray,
) -> float:
    projected, _ = cv2.projectPoints(
        model_points(refs, candidate.theta1_deg, candidate.theta2_deg),
        candidate.rvec,
        candidate.tvec,
        K,
        None,
    )
    delta = projected.reshape(-1, 2) - observed
    return float(np.sqrt(np.mean(np.sum(delta * delta, axis=1))))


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
    all_refs = []
    all_pixels = []
    quotient_systems = []
    corner_pixels = []
    full_systems = []
    full_minimal_refs = []
    full_minimal_pixels = []
    for fixture in fixtures:
        refs = (fixture.center_ref,) + fixture.corner_refs
        pixels, _ = cv2.projectPoints(
            model_points(refs, fixture.theta1_deg, fixture.theta2_deg),
            fixture.rvec,
            fixture.tvec,
            K,
            None,
        )
        pixels = pixels.reshape(-1, 2)
        corners = pixels[1:]
        corner_positions = next(
            positions
            for positions in itertools.combinations(range(4), 3)
            if len({fixture.corner_refs[position].index < 4 for position in positions}) == 2
        )
        minimal_refs = (fixture.center_ref,) + tuple(
            fixture.corner_refs[position] for position in corner_positions
        )
        minimal_pixels = np.vstack([
            pixels[0], *(pixels[position + 1] for position in corner_positions)
        ])
        all_refs.append(refs)
        all_pixels.append(pixels)
        corner_pixels.append(corners)
        quotient_systems.append(
            build_corner_quotient_system(corners, fixture.corner_refs, K)
        )
        full_minimal_refs.append(minimal_refs)
        full_minimal_pixels.append(minimal_pixels)
        full_systems.append(build_four_point_system(minimal_pixels, minimal_refs, K))

    staged_start = time.perf_counter()
    quotient_reports = solve_all_quotient_roots_batch(
        quotient_systems,
        corner_pixels,
        [fixture.corner_refs for fixture in fixtures],
        K,
        julia_bin=args.julia_bin,
        julia_project=args.julia_project,
        julia_depot=args.julia_depot,
    )
    staged_wall = time.perf_counter() - staged_start
    full_start = time.perf_counter()
    full_reports, full_stats = solve_all_full_roots_batch(
        full_systems,
        full_minimal_pixels,
        full_minimal_refs,
        K,
        julia_bin=args.julia_bin,
        julia_project=args.julia_project,
        julia_depot=args.julia_depot,
    )
    full_wall = time.perf_counter() - full_start

    records = []
    failures = []
    for index, fixture in enumerate(fixtures):
        refs = all_refs[index]
        observed = all_pixels[index]
        staged_candidates = []
        for solution in quotient_reports[index].physical_solutions:
            split = split_layer_angles_from_center(
                observed[0], fixture.center_ref.index, K,
                solution.quotient_rvec, solution.tvec, solution.phi_deg,
            )
            if split.circle_residual > 1e-6:
                continue
            if not (-45.0 - 1e-7 <= split.theta1_deg <= 45.0 + 1e-7):
                continue
            if not (-45.0 - 1e-7 <= split.theta2_deg <= 45.0 + 1e-7):
                continue
            quotient_rotation, _ = cv2.Rodrigues(solution.quotient_rvec)
            rvec, _ = cv2.Rodrigues(quotient_rotation @ _rz(split.theta1_deg))
            candidate = PoseCandidate(
                rvec=rvec,
                tvec=solution.tvec,
                theta1_deg=split.theta1_deg,
                theta2_deg=split.theta2_deg,
                reprojection_rms_px=0.0,
            )
            rms = _reprojection_rms(candidate, refs, observed, K)
            if rms <= 1e-4:
                staged_candidates.append(PoseCandidate(
                    rvec=candidate.rvec,
                    tvec=candidate.tvec,
                    theta1_deg=candidate.theta1_deg,
                    theta2_deg=candidate.theta2_deg,
                    reprojection_rms_px=rms,
                ))

        full_candidates = []
        for solution in full_reports[index].physical_solutions:
            candidate = PoseCandidate(
                rvec=solution.rvec,
                tvec=solution.tvec,
                theta1_deg=solution.theta1_deg,
                theta2_deg=solution.theta2_deg,
                reprojection_rms_px=0.0,
            )
            rms = _reprojection_rms(candidate, refs, observed, K)
            if rms <= 1e-4:
                full_candidates.append(PoseCandidate(
                    rvec=candidate.rvec,
                    tvec=candidate.tvec,
                    theta1_deg=candidate.theta1_deg,
                    theta2_deg=candidate.theta2_deg,
                    reprojection_rms_px=rms,
                ))

        gt = PoseCandidate(
            rvec=fixture.rvec,
            tvec=fixture.tvec,
            theta1_deg=fixture.theta1_deg,
            theta2_deg=fixture.theta2_deg,
            reprojection_rms_px=0.0,
        )
        gt_in_staged = any(_candidate_error(gt, item) <= 1e-4 for item in staged_candidates)
        gt_in_full = any(_candidate_error(gt, item) <= 1e-4 for item in full_candidates)
        full_in_staged = all(
            any(_candidate_error(full, staged) <= 1e-4 for staged in staged_candidates)
            for full in full_candidates
        )
        paths_ok = (
            quotient_reports[index].stats.paths_failed == 0
            and full_reports[index].stats.paths_failed == 0
        )
        ok = gt_in_staged and gt_in_full and full_in_staged and paths_ok
        if not ok:
            failures.append(fixture.label)
        record = {
            "label": fixture.label,
            "category": fixture.category,
            "staged_candidates": len(staged_candidates),
            "full_minimal_candidates": len(full_reports[index].physical_solutions),
            "full_five_point_candidates": len(full_candidates),
            "quotient_failed_paths": quotient_reports[index].stats.paths_failed,
            "full_failed_paths": full_reports[index].stats.paths_failed,
            "gt_in_staged": gt_in_staged,
            "gt_in_full": gt_in_full,
            "full_in_staged": full_in_staged,
            "paths_ok": paths_ok,
            "ok": ok,
        }
        records.append(record)
        print(
            f"{fixture.label:20s} staged={len(staged_candidates)} "
            f"full={len(full_reports[index].physical_solutions)}->{len(full_candidates)} "
            f"GT(S/F)={gt_in_staged}/{gt_in_full} Full<=Staged={full_in_staged} "
            f"failed={record['quotient_failed_paths']}/{record['full_failed_paths']}"
        )

    full_times_ms = np.asarray([item.elapsed_seconds * 1000.0 for item in full_stats])
    summary = {
        "protocol": FIXTURE_PROTOCOL,
        "seed": FIXTURE_SEED,
        "cases": len(fixtures),
        "passed": len(fixtures) - len(failures),
        "failed": failures,
        "gt_in_staged": sum(item["gt_in_staged"] for item in records),
        "gt_in_full": sum(item["gt_in_full"] for item in records),
        "full_in_staged": sum(item["full_in_staged"] for item in records),
        "all_paths_ok": all(item["paths_ok"] for item in records),
        "staged_wall_seconds": staged_wall,
        "full_wall_seconds": full_wall,
        "full_initial_ms": float(full_times_ms[0]),
        "full_after_first_p50_ms": float(np.median(full_times_ms[1:])),
        "full_after_first_p95_ms": float(np.percentile(full_times_ms[1:], 95)),
    }
    print(json.dumps(summary, indent=2))
    if args.json_output is not None:
        args.json_output.parent.mkdir(parents=True, exist_ok=True)
        args.json_output.write_text(
            json.dumps({"summary": summary, "records": records}, indent=2) + "\n",
            encoding="utf-8",
        )
    if failures:
        raise SystemExit("Full/Staged set-equivalence gate failed")


if __name__ == "__main__":
    main()
