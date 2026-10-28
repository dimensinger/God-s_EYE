"""Independent experiment: quotient by simultaneous reversal of all four depths.

The reduced ideal is invariant under z -> -z.  Its multiplication matrices,
ordered by parity of the monomial basis, are [0 B_i; C_i 0].  The weighted
action therefore needs an eigendecomposition of B C of half the original size.
Only one root of each sign pair is polished; its partner is recovered exactly.
This file deliberately does not modify the frozen solver or template bank.
"""

from __future__ import annotations

import argparse
from functools import lru_cache
import json
from pathlib import Path
import sys
import time
import warnings

import numpy as np
import scipy.linalg

sys.path.insert(0, str(Path(__file__).resolve().parents[4]))
import cube_2x2_fixed_template as original
from cube_2x2_action_matrix import ActionMatrixDiagnostics, ActionMatrixResult


WEIGHTS = np.array([0.31, -0.73, 1.13, 0.47])


@lru_cache(maxsize=128)
def _basis_indices(basis_tuple):
    basis = np.asarray(basis_tuple)
    even = np.flatnonzero(np.sum(basis, axis=1) % 2 == 0)
    odd = np.flatnonzero(np.sum(basis, axis=1) % 2 == 1)
    lookup = {tuple(e): i for i, e in enumerate(basis)}
    pairs = []
    for variable in range(4):
        denominators, numerators = [], []
        for j, e in enumerate(basis):
            product = e.copy()
            product[variable] += 1
            k = lookup.get(tuple(product))
            if k is not None:
                denominators.append(j)
                numerators.append(k)
        pairs.append((np.asarray(denominators), np.asarray(numerators)))
    return even, odd, pairs


def solve_template_sign(coefficients, bank, template, *, extraction="rayleigh"):
    """Return one representative of each +/- pair, plus original diagnostics."""
    rows, columns = template["shape"]
    pivot = bank.array(template, "pivot")
    free = bank.array(template, "free")
    quotient = len(free)
    relations = np.zeros((columns, quotient))
    pivots = []
    linear_residual = 0.0
    for parity, (block_rows, block_columns) in enumerate(template["blocks"]):
        prefix = f"block{parity}_"
        matrix = np.zeros((block_rows, block_columns))
        matrix.ravel()[bank.array(template, prefix + "dest")] = coefficients.ravel()[bank.array(template, prefix + "source")]
        norms = np.linalg.norm(matrix, axis=1)
        if np.any(norms == 0):
            raise np.linalg.LinAlgError("zero template row")
        matrix /= norms[:, None]
        left = np.asfortranarray(matrix[:, :block_rows])
        right = -matrix[:, block_rows:]
        with warnings.catch_warnings():
            warnings.simplefilter("error", scipy.linalg.LinAlgWarning)
            try:
                lu, swaps = scipy.linalg.lu_factor(left, check_finite=False)
            except scipy.linalg.LinAlgWarning as error:
                raise np.linalg.LinAlgError(str(error)) from error
        representation = scipy.linalg.lu_solve((lu, swaps), right, check_finite=False)
        error = float(np.max(np.abs(left @ representation - right)) /
                      (1.0 + np.max(np.abs(representation))))
        linear_residual = max(linear_residual, error)
        if not np.all(np.isfinite(representation)) or error > 1e-8:
            raise np.linalg.LinAlgError("fixed elimination residual failed")
        relations[np.ix_(bank.array(template, prefix + "pivot"),
                         bank.array(template, prefix + "free_basis"))] = representation
        pivots.extend(np.abs(np.diag(lu)))
    relations[free] = np.eye(quotient)
    actions = relations[bank.array(template, "products")]
    even, odd, pairs = _basis_indices(tuple(map(tuple, bank.array(template, "basis"))))
    if len(even) != len(odd):
        raise ValueError("sign quotient does not have equal parity dimensions")
    blocks_b = actions[:, even[:, None], odd]
    blocks_c = actions[:, odd[:, None], even]
    b = np.einsum("i,ijk->jk", WEIGHTS, blocks_b)
    c = np.einsum("i,ijk->jk", WEIGHTS, blocks_c)
    eigenvalues, even_vectors = np.linalg.eig(b @ c)
    action_values = np.sqrt(eigenvalues.astype(complex))
    if np.any(np.abs(action_values) < 1e-12):
        raise RuntimeError("weighted odd action is too close to zero")
    odd_vectors = (c @ even_vectors) / action_values[None, :]
    if extraction == "rayleigh":
        norm = np.sum(np.abs(even_vectors)**2, axis=0) + np.sum(np.abs(odd_vectors)**2, axis=0)
        numerators = (np.sum(even_vectors.conj()[None] * (blocks_b @ odd_vectors), axis=1)
                      + np.sum(odd_vectors.conj()[None] * (blocks_c @ even_vectors), axis=1))
        roots = (numerators / norm[None, :]).T
    elif extraction == "ratios":
        # Least-squares coordinate ratios over every multiplication pair already
        # inside the basis.  Avoids four dense complex action products.
        vectors = np.empty((quotient, len(even)), dtype=complex)
        vectors[even], vectors[odd] = even_vectors, odd_vectors
        roots = np.empty((len(even), 4), dtype=complex)
        for variable, (denominators, numerators) in enumerate(pairs):
            denominator_vectors = vectors[denominators]
            norm = np.sum(np.abs(denominator_vectors)**2, axis=0)
            if np.any(norm < 1e-30):
                raise RuntimeError("coordinate ratio has no stable denominator")
            roots[:, variable] = np.sum(denominator_vectors.conj() * vectors[numerators], axis=0) / norm
    else:
        raise ValueError(extraction)
    pivots = np.asarray(pivots)
    diag = ActionMatrixDiagnostics(
        template["degree"], rows, columns, len(pivot), quotient,
        template["basis_max_degree"], float(np.min(pivots)),
        float(np.max(pivots) / np.min(pivots)), template["basis_signature"],
    )
    return roots, diag, linear_residual


def recover_sign(system, plan, half_depths, depth_coefficients, scale, *, half_polish=True):
    if not half_polish:
        return original._recover_and_polish(system, plan,
                                            np.concatenate((half_depths, -half_depths)),
                                            depth_coefficients, scale)
    roots, residuals = original._recover_and_polish(system, plan, half_depths,
                                                  depth_coefficients, scale)
    opposite = roots.copy()
    opposite[:, :4] *= -1
    return np.concatenate((roots, opposite)), np.tile(residuals, 2)


def solve_sign_full(system, *, bank=None, depth_scale=16.0, residual_tolerance=1e-7,
                    extraction="rayleigh", half_polish=True):
    bank = original.default_bank() if bank is None else bank
    failures = []
    attempts = 0
    for plan in bank.plans(system):
        templates = bank.by_signature.get(plan.signature, ())
        if not templates:
            continue
        coefficients, depth = original.reduced_coefficients(system, plan, depth_scale)
        if np.max(np.abs(coefficients[~plan.support]), initial=0.0) > 1e-10:
            continue
        for template in templates:
            attempts += 1
            try:
                depths, diagnostics, linear_residual = solve_template_sign(
                    coefficients, bank, template, extraction=extraction)
                roots, residuals = recover_sign(system, plan, depths, depth, depth_scale,
                                               half_polish=half_polish)
                distances = np.linalg.norm(roots[:, None] - roots[None, :], axis=2)
                scales = 1.0 + np.maximum(np.linalg.norm(roots, axis=1)[:, None],
                                         np.linalg.norm(roots, axis=1)[None, :])
                np.fill_diagonal(distances, np.inf)
                if (len(roots) != 32 or not np.all(np.isfinite(roots)) or
                        np.max(residuals) > residual_tolerance or
                        np.min(distances / scales) < 1e-9):
                    raise RuntimeError("root count, separation or square residual failed")
                return ActionMatrixResult(roots, residuals, diagnostics), original.FixedDiagnostics(
                    template["id"], attempts, plan.omitted, plan.permutation, linear_residual)
            except (np.linalg.LinAlgError, RuntimeError, ValueError) as error:
                failures.append(f"{template['id']}/omit={plan.omitted}: {error}")
    raise RuntimeError(f"sign templates exhausted ({attempts} attempts): " + "; ".join(failures[-6:]))


def same_square_original(system, bank, details):
    class SameSquareBank:
        by_signature = bank.by_signature

        def array(self, template, name):
            return bank.array(template, name)

        def plans(self, system):
            return [p for p in bank.plans(system) if p.omitted == details.omitted_equation]

    # A single original template can itself converge to duplicate roots.  Retain
    # the original solver's complete acceptance checks and retries, while fixing
    # the omitted equation so the two algebraic systems are truly identical.
    result, _ = original.solve_fixed_template_full(system, bank=SameSquareBank())
    return result.roots


def main():
    from benchmark_cube_2x2_fixed_templates import cases, set_error, system_and_target
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int)
    parser.add_argument("--random", type=int, default=0)
    parser.add_argument("--seed", type=int, default=20261007)
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--extraction", choices=("rayleigh", "ratios"), default="rayleigh")
    parser.add_argument("--full-polish", action="store_true")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    bank = original.FixedTemplateBank()
    records = []
    for fixture in cases(args.random, args.seed)[:args.limit]:
        system, target, _ = system_and_target(fixture)
        record = {"label": fixture.label}
        try:
            baseline, baseline_details = original.solve_fixed_template_full(system, bank=bank)
            result, details = solve_sign_full(system, bank=bank, extraction=args.extraction,
                                              half_polish=not args.full_polish)
            comparison = (baseline.roots if details.omitted_equation == baseline_details.omitted_equation
                          else same_square_original(system, bank, details))
            root_error = set_error(result.roots, comparison)
            gt_error = float(np.min(np.linalg.norm(result.roots - target, axis=1) /
                                    (1 + np.maximum(np.linalg.norm(result.roots, axis=1), np.linalg.norm(target)))))
            # Independently recompute all residuals, including sign-generated roots.
            keep = [k for k in range(6) if k != details.omitted_equation] + [6]
            residual = max(float(np.max(np.abs(system.evaluate(root)[keep]))) for root in result.roots)
            baseline_ms, sign_ms = [], []
            for repetition in range(args.repeats):
                # Alternate ordering to reduce systematic clock/thermal bias.
                order = ("baseline", "sign") if repetition % 2 == 0 else ("sign", "baseline")
                for name in order:
                    start = time.perf_counter()
                    if name == "baseline":
                        original.solve_fixed_template_full(system, bank=bank)
                        baseline_ms.append((time.perf_counter() - start) * 1000)
                    else:
                        solve_sign_full(system, bank=bank, extraction=args.extraction,
                                        half_polish=not args.full_polish)
                        sign_ms.append((time.perf_counter() - start) * 1000)
            record.update(ok=root_error < 1e-7 and gt_error < 1e-7 and residual < 1e-7,
                          root_count=len(result.roots), root_error=root_error, gt_error=gt_error,
                          residual=residual, baseline_ms=baseline_ms, sign_ms=sign_ms,
                          attempts=details.attempts, baseline_attempts=baseline_details.attempts,
                          template=details.template_id, quotient_dimension=result.diagnostics.quotient_dimension)
        except (RuntimeError, ValueError, np.linalg.LinAlgError) as error:
            record.update(ok=False, error=str(error))
        records.append(record)
    summary = {"cases": len(records), "passed": sum(r["ok"] for r in records),
               "extraction": args.extraction, "half_polish": not args.full_polish,
               "failures": [r for r in records if not r["ok"]],
               "max_root_error": max((r.get("root_error", 0) for r in records), default=0),
               "max_residual": max((r.get("residual", 0) for r in records), default=0),
               "extra_attempts": sum(r.get("attempts", 1) - 1 for r in records),
               "baseline_extra_attempts": sum(r.get("baseline_attempts", 1) - 1 for r in records)}
    for name in ("baseline", "sign"):
        values = [v for r in records for v in r.get(name + "_ms", ())]
        if values:
            summary[name] = dict(zip(("p50_ms", "p95_ms", "max_ms"),
                                     map(float, np.percentile(values, [50, 95, 100]))))
    print(json.dumps(summary, indent=2))
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps({"summary": summary, "records": records}, indent=2), encoding="utf-8")
    if summary["passed"] != summary["cases"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
