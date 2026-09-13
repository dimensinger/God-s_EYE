"""Adversarial chart-boundary audit for the projective depth-sign quotient.

A valid square polynomial system may have a root whose chart depth is zero.
At that point its 3-variable affine ratio representation is at infinity.  The
wrong chart can still yield 32 numerical entries with tiny Newton residuals,
because different starting points converge to duplicate finite roots.  This
audit independently checks root sets and separation, and verifies that another
coordinate chart recovers the original 32-root set.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import warnings

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[4]))
from core.shared import camera_matrix
from benchmark_cube_2x2_fixed_templates import cases, set_error, system_and_target
from cube_2x2_fixed_template import FixedTemplateBank, reduced_coefficients, solve_fixed_template_full, _recover_and_polish
from cube_2x2_polynomial import build_corner_quotient_system
from cube_2x2_projective_experiment import compile_template, solve_projective
from cube_pnp_prototype import model_points
from generate_cube_2x2_fixed_templates import training_system


def camera_at_corner(fixture, zero_index=0):
    """Produce a polynomial case with a known signed depth exactly equal to zero.

    No physically visible zero-length ray is asserted.  Its pixel is arbitrary,
    which is legitimate for this algebraic boundary test because its depth is
    zero and hence every product containing this bearing vanishes at the root.
    """
    points = model_points(fixture.corner_refs, fixture.theta1_deg, fixture.theta2_deg)
    rotation, _ = cv2.Rodrigues(fixture.rvec)
    camera_points = (rotation @ (points - points[zero_index]).T).T
    intrinsic = camera_matrix(800, 720)
    pixels = np.empty((4, 2))
    for index, point in enumerate(camera_points):
        if index == zero_index:
            pixels[index] = [400.0, 360.0]
        else:
            homogeneous = intrinsic @ point
            pixels[index] = homogeneous[:2] / homogeneous[2]
    system = build_corner_quotient_system(pixels, fixture.corner_refs, intrinsic)
    angle = np.deg2rad(fixture.theta1_deg + fixture.theta2_deg)
    target = np.r_[np.linalg.norm(camera_points, axis=1) * np.sign(camera_points[:, 2]),
                   np.cos(angle), np.sin(angle)]
    return system, target


def relative_separation(roots):
    norms = np.linalg.norm(roots, axis=1)
    distances = np.linalg.norm(roots[:, None] - roots[None, :], axis=2)
    distances /= 1 + np.maximum(norms[:, None], norms[None, :])
    np.fill_diagonal(distances, np.inf)
    return float(np.min(distances))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=Path(__file__).parent / "output" / "projective_chart_audit.json")
    args = parser.parse_args()
    bank = FixedTemplateBank()
    seen = set()
    fixtures = []
    for fixture in cases():
        system, _, _ = system_and_target(fixture)
        plan = bank.plans(system)[0]
        family = (fixture.label.split("_")[0], plan.angle_rank)
        if family not in seen:
            fixtures.append(fixture)
            seen.add(family)
    rng = np.random.default_rng(20261129)
    records = []
    for fixture in fixtures:
        system, target = camera_at_corner(fixture)
        record = {"label": fixture.label, "known_root_residual": float(np.max(np.abs(system.evaluate(target)))), "charts": []}
        try:
            reference, details = solve_fixed_template_full(system, bank=bank)
            record["baseline_target_error"] = float(np.min(np.linalg.norm(reference.roots - target, axis=1)))
            plan = next(p for p in bank.plans(system)
                        if p.omitted == details.omitted_equation and p.permutation == details.permutation
                        and any(t["id"] == details.template_id for t in bank.by_signature.get(p.signature, ())))
            training = training_system([ref.index for ref in fixture.corner_refs], rng)
            train_plan = next(p for p in bank.plans(training) if p.signature == plan.signature)
            train_coefficients, _ = reduced_coefficients(training, train_plan)
            coefficients, depth = reduced_coefficients(system, plan)
            for chart in range(4):
                result = {"chart": chart, "contains_known_zero_depth": plan.permutation[chart] == 0}
                try:
                    template = compile_template(train_coefficients, plan.angle_rank, chart=chart)
                    with warnings.catch_warnings(record=True) as caught:
                        warnings.simplefilter("always")
                        raw = solve_projective(coefficients, plan.angle_rank, template)
                    roots, residuals = _recover_and_polish(system, plan, raw, depth, 16.0)
                    error = set_error(reference.roots, roots)
                    separation = relative_separation(roots)
                    result.update(root_count=len(roots), root_error=error,
                                  max_residual=float(np.max(residuals)), separation=separation,
                                  warnings=[str(w.message) for w in caught],
                                  matches_all_roots=bool(error < 1e-7),
                                  accepted_by_full_checks=bool(len(roots) == 32 and np.all(np.isfinite(roots))
                                                              and np.max(residuals) < 1e-7 and separation >= 1e-9))
                except (RuntimeError, ValueError, np.linalg.LinAlgError) as error:
                    result.update(error=str(error), matches_all_roots=False, accepted_by_full_checks=False)
                record["charts"].append(result)
            record["has_valid_chart"] = any(r["matches_all_roots"] for r in record["charts"])
            record["no_false_acceptance"] = all(not r["accepted_by_full_checks"] or r["matches_all_roots"]
                                                for r in record["charts"])
        except (RuntimeError, ValueError, np.linalg.LinAlgError) as error:
            record["baseline_error"] = str(error)
        records.append(record)
    summary = {"families": len(records), "valid_chart_families": sum(r.get("has_valid_chart", False) for r in records),
               "false_acceptances": sum(not r.get("no_false_acceptance", True) for r in records)}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps({"summary": summary, "records": records}, indent=2), encoding="utf-8")
    print(json.dumps({"summary": summary, "records": records}, indent=2))


if __name__ == "__main__":
    main()
