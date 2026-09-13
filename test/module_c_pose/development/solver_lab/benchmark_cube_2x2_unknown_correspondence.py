"""阶段 E：1632 未知对应基线、D4 无损约简与冗余距离式验收。"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys
import time

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

PROJECT_ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(PROJECT_ROOT))

from core.shared import camera_matrix  # noqa: E402
from benchmark_cube_2x2_fixed_templates import cases  # noqa: E402
from cube_2x2_polynomial import ground_truth_variables, quotient_pose  # noqa: E402
from cube_2x2_projective_template import (  # noqa: E402
    ProjectiveTemplateBank,
    solve_projective_template_full,
)
from cube_2x2_unknown_correspondence import (  # noqa: E402
    assignment_orbits,
    build_assignment_system,
    d4_assignment_key,
    enumerate_cross_layer_assignments,
    recover_quotient_candidates,
    redundant_equation_roots,
    refs_for_assignment,
    split_unknown_center_candidates,
    systems_equal,
)
from cube_pnp_prototype import model_points  # noqa: E402
from cube_pnp_symmetry import canonical_mapping_key  # noqa: E402


def normalized_root_error(roots: np.ndarray, target: np.ndarray) -> float:
    if len(roots) == 0:
        return math.inf
    roots = np.asarray(roots)
    target = np.asarray(target)
    errors = np.linalg.norm(roots - target, axis=1)
    errors /= 1.0 + np.maximum(np.linalg.norm(roots, axis=1), np.linalg.norm(target))
    return float(np.min(errors))


def root_set_error(left: np.ndarray, right: np.ndarray) -> float:
    left = np.asarray(left)
    right = np.asarray(right)
    if len(left) == 0 and len(right) == 0:
        return 0.0
    if len(left) != len(right) or len(left) == 0:
        return math.inf
    scales = 1.0 + np.maximum(
        np.linalg.norm(left, axis=1)[:, None],
        np.linalg.norm(right, axis=1)[None, :],
    )
    distances = np.linalg.norm(left[:, None] - right[None, :, :], axis=2) / scales
    rows, columns = linear_sum_assignment(distances)
    return float(np.max(distances[rows, columns]))


def rotation_error_deg(left: np.ndarray, right: np.ndarray) -> float:
    a, _ = cv2.Rodrigues(left)
    b, _ = cv2.Rodrigues(right)
    cosine = np.clip((np.trace(a @ b.T) - 1.0) / 2.0, -1.0, 1.0)
    return math.degrees(math.acos(float(cosine)))


def run_case(fixture, case_index, assignments, orbits, K, bank):
    projected, _ = cv2.projectPoints(
        model_points(fixture.corner_refs, fixture.theta1_deg, fixture.theta2_deg),
        fixture.rvec, fixture.tvec, K, None,
    )
    projected = projected.reshape(4, 2)
    rng = np.random.default_rng(20260930 + case_index)
    order = rng.permutation(4)
    image_points = projected[order]
    true_assignment = tuple(fixture.corner_refs[index].index for index in order)
    true_refs = refs_for_assignment(true_assignment)
    center_2d, _ = cv2.projectPoints(
        model_points((fixture.center_ref,), fixture.theta1_deg, fixture.theta2_deg),
        fixture.rvec, fixture.tvec, K, None,
    )
    center_2d = center_2d.reshape(2)
    target = ground_truth_variables(
        image_points, true_refs, K,
        quotient_pose(fixture.rvec, fixture.theta1_deg), fixture.tvec,
        fixture.theta1_deg + fixture.theta2_deg,
    )

    full_started = time.perf_counter()
    full_results = {}
    full_roots = 0
    full7_roots = 0
    physical_candidates = 0
    for assignment in assignments:
        system = build_assignment_system(image_points, assignment, K)
        result, _ = solve_projective_template_full(system, bank=bank)
        feasible = redundant_equation_roots(system, result.roots)
        physical = recover_quotient_candidates(
            image_points, assignment, K, feasible
        )
        full_results[assignment] = (system, result.roots, feasible, physical)
        full_roots += len(result.roots)
        full7_roots += len(feasible)
        physical_candidates += len(physical)
    full_ms = 1000.0 * (time.perf_counter() - full_started)

    true_system, true_roots, true_feasible, _ = full_results[true_assignment]
    gt_square_error = normalized_root_error(true_roots, target)
    gt_full7_error = normalized_root_error(true_feasible, target)
    true_candidates = recover_quotient_candidates(
        image_points, true_assignment, K, true_feasible
    )
    gt_pose_error = min((
        max(
            abs((candidate.phi_deg - fixture.theta1_deg - fixture.theta2_deg + 180.0) % 360.0 - 180.0),
            rotation_error_deg(candidate.quotient_rvec, quotient_pose(fixture.rvec, fixture.theta1_deg)),
            float(np.linalg.norm(candidate.tvec - fixture.tvec)),
        )
        for candidate in true_candidates
    ), default=math.inf)
    quotient_candidates = [
        candidate
        for _, _, _, candidates_for_assignment in full_results.values()
        for candidate in candidates_for_assignment
    ]
    full_pose_candidates = split_unknown_center_candidates(
        quotient_candidates, center_2d, K
    )
    gt_full_pose_error = min((
        max(
            rotation_error_deg(candidate.rvec, fixture.rvec),
            float(np.linalg.norm(candidate.tvec - fixture.tvec)),
            abs((candidate.theta1_deg - fixture.theta1_deg + 180.0) % 360.0 - 180.0),
            abs((candidate.theta2_deg - fixture.theta2_deg + 180.0) % 360.0 - 180.0),
        )
        for candidate in full_pose_candidates
        if candidate.assignment == true_assignment
        and candidate.center_index == fixture.center_ref.index
    ), default=math.inf)
    full_pose_orbit_count = len({
        canonical_mapping_key(
            (candidate.center_index,), candidate.assignment
        )
        for candidate in full_pose_candidates
    })

    reduced_started = time.perf_counter()
    square_superset_set_error_max = 0.0
    full7_set_error_max = 0.0
    system_error_count = 0
    reduced_square_roots = 0
    reduced_full7_roots = 0
    reduced_physical_candidates = 0
    representative_solves = 0
    reduced_results = {}
    for orbit in orbits:
        representative = orbit.representative
        system = build_assignment_system(image_points, representative, K)
        result, _ = solve_projective_template_full(system, bank=bank)
        feasible = redundant_equation_roots(system, result.roots)
        representative_solves += 1
        reduced_square_roots += len(result.roots) * len(orbit.members)
        reduced_full7_roots += len(feasible) * len(orbit.members)
        representative_candidates = recover_quotient_candidates(
            image_points, representative, K, feasible
        )
        representative_physical = len(representative_candidates)
        reduced_results[representative] = (
            system, result.roots, feasible, representative_candidates
        )
        reduced_physical_candidates += representative_physical * len(orbit.members)
    reduced_ms = 1000.0 * (time.perf_counter() - reduced_started)

    audit_started = time.perf_counter()
    for orbit in orbits:
        system, roots, feasible, representative_candidates = reduced_results[
            orbit.representative
        ]
        representative_physical = len(representative_candidates)
        for member in orbit.members:
            full_system, member_roots, member_feasible, member_candidates = full_results[member]
            if not systems_equal(system, full_system):
                system_error_count += 1
            square_superset_set_error_max = max(
                square_superset_set_error_max,
                root_set_error(roots, member_roots),
            )
            full7_set_error_max = max(
                full7_set_error_max, root_set_error(feasible, member_feasible)
            )
            if len(member_candidates) != representative_physical:
                system_error_count += 1
    equivalence_audit_ms = 1000.0 * (time.perf_counter() - audit_started)

    true_orbit = next(orbit for orbit in orbits if true_assignment in orbit.members)
    canonical_system, canonical_roots, canonical_feasible, _ = full_results[
        true_orbit.representative
    ]
    if not systems_equal(true_system, canonical_system):
        raise RuntimeError("true D4 representative changed the polynomial system")
    gt_canonical_error = normalized_root_error(canonical_roots, target)
    passed = bool(
        gt_square_error < 1e-7
        and gt_full7_error < 1e-7
        and gt_canonical_error < 1e-7
        and gt_pose_error < 1e-4
        and gt_full_pose_error < 1e-4
        and full7_set_error_max < 1e-7
        and system_error_count == 0
        and full_roots == reduced_square_roots
        and full7_roots == reduced_full7_roots
        and physical_candidates == reduced_physical_candidates
    )
    return {
        "index": case_index,
        "label": fixture.label,
        "true_assignment": true_assignment,
        "true_canonical_assignment": d4_assignment_key(true_assignment),
        "passed": passed,
        "gt_square_error": gt_square_error,
        "gt_full7_error": gt_full7_error,
        "gt_canonical_error": gt_canonical_error,
        "gt_pose_error": gt_pose_error,
        "gt_full_pose_error": gt_full_pose_error,
        "full_hypotheses": len(assignments),
        "representative_solves": representative_solves,
        "full_square_roots": full_roots,
        "full7_roots": full7_roots,
        "physical_candidates": physical_candidates,
        "full_pose_candidates": len(full_pose_candidates),
        "full_pose_orbit_count": full_pose_orbit_count,
        # 不同的数值零可能令模板选择不同的省略式；32根方形超集并非最终候选集。
        # 真正要求集合等价的是经过完整七式过滤后的 ``full7`` 集合。
        "square_superset_set_error_max": square_superset_set_error_max,
        "full7_set_error_max": full7_set_error_max,
        "system_error_count": system_error_count,
        "full_ms": full_ms,
        "d4_ms": reduced_ms,
        "equivalence_audit_ms": equivalence_audit_ms,
        "measured_speedup": full_ms / reduced_ms,
        "algebraic_solve_reduction": len(assignments) / representative_solves,
        "redundant_equation_root_keep_rate": full7_roots / full_roots,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cases", type=int, default=20)
    parser.add_argument("--seed", type=int, default=20260923)
    parser.add_argument(
        "--output", type=Path,
        default=Path(__file__).parent / "output" / "cube_2x2_unknown_e",
    )
    args = parser.parse_args()
    if args.cases < 1:
        parser.error("--cases must be positive")
    assignments = enumerate_cross_layer_assignments()
    orbits = assignment_orbits(assignments)
    fixtures = cases(args.cases, args.seed)
    K = camera_matrix(800, 720)
    bank = ProjectiveTemplateBank()
    records = []
    for index, fixture in enumerate(fixtures):
        record = run_case(fixture, index, assignments, orbits, K, bank)
        records.append(record)
        print(
            f"[{index + 1:03d}/{len(fixtures):03d}] {fixture.label:<24s} "
            f"GT={record['gt_full7_error']:.2e} full/D4="
            f"{record['full_ms']:.1f}/{record['d4_ms']:.1f}ms "
            f"x{record['measured_speedup']:.2f} roots="
            f"{record['full_square_roots']}->{record['full7_roots']} "
            f"{'PASS' if record['passed'] else 'FAIL'}",
            flush=True,
        )
    numeric = lambda key: np.asarray([record[key] for record in records], dtype=float)
    summary = {
        "schema": 1,
        "protocol": "unknown-four-corner-one-center-e-v1",
        "case_count": len(records),
        "recall_count": sum(record["passed"] for record in records),
        "full_hypotheses": len(assignments),
        "d4_orbits": len(orbits),
        "orbit_sizes": sorted({len(orbit.members) for orbit in orbits}),
        "distance_signature_classes": len({orbit.distance_signature for orbit in orbits}),
        "algebraic_solve_reduction": len(assignments) / len(orbits),
        "full_time_median_ms": float(np.median(numeric("full_ms"))),
        "full_time_p95_ms": float(np.percentile(numeric("full_ms"), 95)),
        "d4_time_median_ms": float(np.median(numeric("d4_ms"))),
        "d4_time_p95_ms": float(np.percentile(numeric("d4_ms"), 95)),
        "measured_speedup_median": float(np.median(numeric("measured_speedup"))),
        "gt_full7_error_max": float(np.max(numeric("gt_full7_error"))),
        "gt_pose_error_max": float(np.max(numeric("gt_pose_error"))),
        "gt_full_pose_error_max": float(np.max(numeric("gt_full_pose_error"))),
        "square_superset_set_error_max": float(
            np.max(numeric("square_superset_set_error_max"))
        ),
        "full7_set_error_max": float(np.max(numeric("full7_set_error_max"))),
        "redundant_equation_root_keep_rate_median": float(
            np.median(numeric("redundant_equation_root_keep_rate"))
        ),
        "full7_root_counts": sorted({record["full7_roots"] for record in records}),
        "physical_candidate_counts": sorted({
            record["physical_candidates"] for record in records
        }),
        "full_pose_candidate_counts": sorted({
            record["full_pose_candidates"] for record in records
        }),
        "full_pose_orbit_counts": sorted({
            record["full_pose_orbit_count"] for record in records
        }),
        "records": records,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: value for key, value in summary.items() if key != "records"}, indent=2))
    if summary["recall_count"] != len(records):
        raise SystemExit("unknown-correspondence GT/candidate-set recall failed")


if __name__ == "__main__":
    main()
