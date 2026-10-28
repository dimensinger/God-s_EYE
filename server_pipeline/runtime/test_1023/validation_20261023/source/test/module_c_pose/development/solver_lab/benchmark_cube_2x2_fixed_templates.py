"""固定模板验收：冻结272例、独立随机姿态、根集合和分位数计时。"""

from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import replace
import json
import os
from pathlib import Path
import platform
import sys
import time

import cv2
import numpy as np
import scipy
from scipy.optimize import linear_sum_assignment

sys.path.insert(0, str(Path(__file__).resolve().parents[4]))
from core.shared import camera_matrix
from cube_2x2_action_matrix import solve_action_matrix, solve_action_matrix_full
from cube_2x2_fixed_template import FixedTemplateBank, solve_fixed_template_full
from cube_2x2_polynomial import build_corner_quotient_system, ground_truth_variables, quotient_pose
from cube_pnp_identity_fixtures import generate_identity_fixtures
from cube_pnp_polynomial import QuadraticPolynomialSystem
from cube_pnp_prototype import model_points


def set_error(left, right):
    if len(left) != len(right) or len(left) == 0:
        return float("inf")
    scales = 1.0 + np.maximum(np.linalg.norm(left, axis=1)[:, None], np.linalg.norm(right, axis=1)[None, :])
    distances = np.linalg.norm(left[:, None] - right[None, :], axis=2) / scales
    rows, columns = linear_sum_assignment(distances)
    return float(np.max(distances[rows, columns]))


def complete_roots(system, roots):
    return np.asarray([r for r in roots if np.max(np.abs(system.evaluate(r))) <= 1e-6])


def cases(random_count=0, seed=20260923):
    fixtures = generate_identity_fixtures()
    if not random_count:
        return fixtures
    rng = np.random.default_rng(seed)
    result = []
    for i in range(random_count):
        template = fixtures[(i % 68) * 4]
        angles = rng.uniform(-44, 44, 2)
        if i % 5 == 0:
            angles[1] = -angles[0] + rng.uniform(-0.05, 0.05)
        elif i % 5 == 1:
            angles = rng.choice([-1, 1]) * rng.uniform(43, 44.9, 2)
        permutation = rng.permutation(4)
        result.append(replace(template, label=f"random_{seed}_{i}",
                              corner_refs=tuple(template.corner_refs[k] for k in permutation),
                              rvec=rng.normal(size=(3, 1)),
                              tvec=np.array([[rng.uniform(-1, 1)], [rng.uniform(-1, 1)],
                                             [rng.uniform(8, 24)]]),
                              theta1_deg=float(angles[0]), theta2_deg=float(angles[1])))
    return result


def system_and_target(fixture):
    K = camera_matrix(800, 720)
    pixels, _ = cv2.projectPoints(model_points(fixture.corner_refs, fixture.theta1_deg, fixture.theta2_deg),
                                  fixture.rvec, fixture.tvec, K, None)
    pixels = pixels.reshape(4, 2)
    system = build_corner_quotient_system(pixels, fixture.corner_refs, K)
    target = ground_truth_variables(pixels, fixture.corner_refs, K,
                                    quotient_pose(fixture.rvec, fixture.theta1_deg), fixture.tvec,
                                    fixture.theta1_deg + fixture.theta2_deg)
    return system, target, pixels


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--random", type=int, default=0)
    parser.add_argument("--seed", type=int, default=20260923)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--dynamic", action="store_true")
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--output", type=Path, default=Path(__file__).parent / "output" / "fixed_templates")
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats must be positive")
    if args.random < 0 or (args.limit is not None and args.limit < 1):
        parser.error("--random must be nonnegative and --limit must be positive")
    bank = FixedTemplateBank()
    records = []
    started = time.perf_counter()
    for i, fixture in enumerate(cases(args.random, args.seed)[:args.limit]):
        system, target, _ = system_and_target(fixture)
        record = dict(index=i, label=fixture.label,
                      layout=[ref.index for ref in fixture.corner_refs])
        try:
            # Cold geometry planning recorded separately from warm solve latency.
            cold_started = time.perf_counter()
            result, details = solve_fixed_template_full(system, bank=bank)
            cold_ms = 1000 * (time.perf_counter() - cold_started)
            warm_samples = []
            for _ in range(args.repeats):
                warm_started = time.perf_counter()
                result, details = solve_fixed_template_full(system, bank=bank)
                warm_samples.append(1000 * (time.perf_counter() - warm_started))
            warm_ms = float(np.median(warm_samples))
            gt_error = float(np.min(np.linalg.norm(result.roots - target, axis=1) /
                                    (1 + np.maximum(np.linalg.norm(result.roots, axis=1), np.linalg.norm(target)))))
            complete = complete_roots(system, result.roots)
            record.update(ok=gt_error < 1e-7, gt_error=gt_error, root_count=len(result.roots),
                          complete_count=len(complete), template=details.template_id,
                          attempts=details.attempts, omitted=details.omitted_equation,
                          permutation=details.permutation, cold_ms=cold_ms, warm_ms=warm_ms,
                          warm_samples_ms=warm_samples,
                          min_pivot=result.diagnostics.pivot_min_abs,
                          square_residual=float(np.max(result.residuals)))
            if args.dynamic:
                keep = [k for k in range(6) if k != details.omitted_equation] + [6]
                square = QuadraticPolynomialSystem(system.quadratic[keep], system.linear[keep],
                                                   system.constant[keep], system.variable_names)
                dynamic_same = solve_action_matrix(square)
                record["square_set_error"] = set_error(result.roots, dynamic_same.roots)
                dynamic_full, _, _, _ = solve_action_matrix_full(system)
                record["complete_set_error"] = set_error(complete, complete_roots(system, dynamic_full.roots))
                record["ok"] &= record["square_set_error"] < 1e-7 and record["complete_set_error"] < 1e-7
        except (RuntimeError, ValueError, np.linalg.LinAlgError) as error:
            record.update(ok=False, error=str(error))
        records.append(record)
        if not record["ok"] or (i + 1) % 68 == 0:
            print(json.dumps(record), flush=True)
    times = [t for r in records for t in r.get("warm_samples_ms", [])]
    summary = dict(cases=len(records), passed=sum(r["ok"] for r in records),
                   random_seed=args.seed if args.random else None,
                   dynamic_comparison=args.dynamic,
                   repeats=args.repeats, warm_samples=len(times),
                   p50_ms=float(np.median(times)) if times else None,
                   p95_ms=float(np.percentile(times, 95)) if times else None,
                   max_ms=max(times) if times else None,
                   first_call_p95_ms=float(np.percentile([r["cold_ms"] for r in records if "cold_ms" in r], 95)) if times else None,
                   retries=sum(r.get("attempts", 1) - 1 for r in records), dynamic_fallbacks=0,
                   templates=dict(Counter(r.get("template", "failed") for r in records)),
                   min_pivot=min((r["min_pivot"] for r in records if "min_pivot" in r), default=None),
                   gt_error_max=max((r["gt_error"] for r in records if "gt_error" in r), default=None),
                   square_residual_max=max((r["square_residual"] for r in records if "square_residual" in r), default=None),
                   root_counts=sorted({r["root_count"] for r in records if "root_count" in r}),
                   complete_counts=sorted({r["complete_count"] for r in records if "complete_count" in r}),
                   threads={k: os.environ.get(k) for k in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS")},
                   python=sys.version, numpy=np.__version__, scipy=scipy.__version__, platform=platform.platform(),
                   wall_seconds=time.perf_counter() - started)
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "benchmark.json").write_text(json.dumps(dict(summary=summary, records=records), indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    if summary["passed"] != len(records):
        raise SystemExit("fixed template gate failed")


if __name__ == "__main__":
    main()
