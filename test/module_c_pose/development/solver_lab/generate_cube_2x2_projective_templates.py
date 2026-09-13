"""Offline generation and correctness check for projective depth templates."""

from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[4]))
from cube_2x2_fixed_template import (FixedTemplateBank, reduced_coefficients,
                                     solve_fixed_template_full, _recover_and_polish)
from cube_2x2_projective_experiment import (ProjectiveTemplate, compile_template,
                                           solve_projective)
from generate_cube_2x2_fixed_templates import training_system
from benchmark_cube_2x2_fixed_templates import cases, system_and_target, set_error


ARRAY_FIELDS = ("pivot", "free", "products", "dest", "source", "basis")
DEFAULT_PATH = Path(__file__).with_name("reference") / "cube_2x2_projective_templates.npz"


def generate(path=DEFAULT_PATH, variants=2, seed=20260928):
    original = FixedTemplateBank()
    templates, arrays, failures = [], {}, []
    for number, signature in enumerate(original.priority):
        representatives = original.by_signature[signature]
        rng = np.random.default_rng(seed + number)
        for variant in range(variants):
            system = training_system(representatives[0]["layouts"][variant % len(representatives[0]["layouts"])], rng)
            plan = next(plan for plan in original.plans(system) if plan.signature == signature)
            coeff, _ = reduced_coefficients(system, plan)
            n_quadratic = 3 if plan.angle_rank == 2 else 4
            anchors = [int(i) for i in np.argsort(-abs(coeff[:n_quadratic, 0])) if abs(coeff[i, 0]) > 1e-14]
            for chart in (3, 0, 1, 2):
                for anchor in anchors:
                    template_id = f"p{number:02d}v{variant}c{chart}a{anchor}"
                    try:
                        template = compile_template(coeff, plan.angle_rank, chart, anchor)
                    except (ValueError, RuntimeError, np.linalg.LinAlgError) as error:
                        failures.append(dict(id=template_id, error=str(error)))
                        continue
                    templates.append(dict(id=template_id, signature=signature,
                                          shape=list(template.shape), degree=template.degree,
                                          angle_rank=plan.angle_rank, chart=chart, anchor=anchor,
                                          variant=variant))
                    arrays.update({template_id + "_" + key: np.asarray(getattr(template, key), dtype=np.int32)
                                   for key in ARRAY_FIELDS})
        print(signature, "templates", sum(t["signature"] == signature for t in templates), flush=True)
    # Put chart/anchor variants adjacent before moving to another training sample.
    metadata = dict(format_version=1, training_seed=seed, variants=variants,
                    signature_order=list(original.priority), templates=templates,
                    training_failures=failures,
                    construction="depth ratios and signed square-root scale recovery",
                    coefficient_order="descending (total degree, lexicographic) in 3 variables, degree <=4")
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, metadata=json.dumps(metadata), **arrays)
    path.with_suffix(".json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return metadata


def load(path=DEFAULT_PATH):
    grouped = {}
    with np.load(path, allow_pickle=False) as data:
        metadata = json.loads(str(data["metadata"]))
        for record in metadata["templates"]:
            fields = {key: data[record["id"] + "_" + key] for key in ARRAY_FIELDS}
            template = ProjectiveTemplate(shape=tuple(record["shape"]), degree=record["degree"],
                                          anchor=record["anchor"], chart=record["chart"], **fields)
            grouped.setdefault(record["signature"], []).append((record, template))
    return grouped


def validate(path, random_count, seed, output):
    bank = FixedTemplateBank()
    grouped = load(path)
    records = []
    for index, fixture in enumerate(cases(random_count, seed)):
        system, target, _ = system_and_target(fixture)
        reference, details = solve_fixed_template_full(system, bank=bank)
        signature = next(t["signature"] for t in bank.metadata["templates"] if t["id"] == details.template_id)
        plan = next(p for p in bank.plans(system) if p.omitted == details.omitted_equation and
                    p.permutation == details.permutation and p.signature == signature)
        coeff, depth = reduced_coefficients(system, plan)
        record = dict(index=index, signature=signature, angle_rank=plan.angle_rank)
        errors = []
        for attempt, (template_record, template) in enumerate(grouped[signature], start=1):
            try:
                depths = solve_projective(coeff, plan.angle_rank, template)
                if not np.all(np.isfinite(depths)):
                    raise RuntimeError("nonfinite projective depths")
                roots, residuals = _recover_and_polish(system, plan, depths, depth, 16.0)
                norms = np.linalg.norm(roots, axis=1)
                distances = np.linalg.norm(roots[:, None] - roots[None, :], axis=2)
                distances /= 1 + np.maximum(norms[:, None], norms[None, :])
                np.fill_diagonal(distances, np.inf)
                if len(roots) != 32 or np.max(residuals) > 1e-7 or np.min(distances) < 1e-9:
                    raise RuntimeError("root count, square residual, or separation failed")
                error = set_error(roots, reference.roots)
                gt = np.min(np.linalg.norm(roots-target, axis=1)/(1+np.linalg.norm(target)))
                record.update(ok=bool(error < 1e-7), template=template_record["id"],
                              attempts=attempt, error=error, gt_error=float(gt),
                              residual=float(np.max(residuals)))
                break
            except (ValueError, RuntimeError, np.linalg.LinAlgError) as error:
                errors.append(str(error))
        else:
            record.update(ok=False, errors=errors)
        records.append(record)
        if not record["ok"] or index % 272 == 0:
            print(json.dumps(record), flush=True)
    summary = dict(cases=len(records), passed=sum(r["ok"] for r in records),
                   retries=sum(r.get("attempts", 1)-1 for r in records),
                   max_attempts=max(r.get("attempts", 0) for r in records),
                   error_max=max((r["error"] for r in records if r["ok"]), default=None),
                   templates=dict(Counter(r.get("template", "failed") for r in records)))
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(dict(summary=summary, records=records), indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--bank", type=Path, default=DEFAULT_PATH)
    parser.add_argument("--variants", type=int, default=2)
    parser.add_argument("--skip-generation", action="store_true")
    parser.add_argument("--random", type=int, default=0)
    parser.add_argument("--seed", type=int, default=20261007)
    parser.add_argument("--output", type=Path, default=Path(__file__).parent / "output" / "projective_bank_validation.json")
    args = parser.parse_args()
    if not args.skip_generation:
        generate(args.bank, args.variants)
    validate(args.bank, args.random, args.seed, args.output)


if __name__ == "__main__":
    main()
