"""Exploratory 3-variable solver using the global depth-sign symmetry.

Training calls QR/RREF offline. Frozen examples then use a fixed 68x84 (rank 2)
or 27x35 (rank 1) template and recover the two global depth signs explicitly.
This experiment leaves all production solvers and frozen artifacts unchanged.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from itertools import product
import json
from pathlib import Path
import sys

import numpy as np
import scipy.linalg

sys.path.insert(0, str(Path(__file__).resolve().parents[4]))
from cube_2x2_action_matrix import _ordered_rref
from cube_2x2_fixed_template import (EXPONENTS, FixedTemplateBank, reduced_coefficients,
                                     _recover_and_polish, solve_fixed_template_full)
from benchmark_cube_2x2_fixed_templates import cases, system_and_target, set_error
from generate_cube_2x2_fixed_templates import training_system


def monomials(degree):
    return sorted((e for e in product(range(degree + 1), repeat=3) if sum(e) <= degree),
                  key=lambda e: (sum(e), e), reverse=True)


COEFF_EXP = monomials(4)
COEFF_INDEX = {e: i for i, e in enumerate(COEFF_EXP)}
ZERO = COEFF_INDEX[(0, 0, 0)]


def multiply(a, b):
    result = np.zeros(len(COEFF_EXP))
    for i in np.flatnonzero(a):
        for j in np.flatnonzero(b):
            e = tuple(x + y for x, y in zip(COEFF_EXP[i], COEFF_EXP[j]))
            result[COEFF_INDEX[e]] += a[i] * b[j]
    return result


def projective_coefficients(coefficients, angle_rank, chart=3, anchor=None):
    """x_chart=1, rho=d_chart^2; eliminate rho with one nonzero constant."""
    n_quadratic = 3 if angle_rank == 2 else 4
    if anchor is None:
        anchor = int(np.argmax(np.abs(coefficients[:n_quadratic, 0])))
    constants = coefficients[:n_quadratic, 0]
    if abs(constants[anchor]) < 1e-15:
        raise ValueError("no constant equation available for scale recovery")
    homogeneous = np.zeros((n_quadratic, len(COEFF_EXP)))
    for i in range(n_quadratic):
        for exponent, value in zip(EXPONENTS, coefficients[i]):
            if sum(exponent) == 2:
                key = tuple(power for j, power in enumerate(exponent) if j != chart)
                homogeneous[i, COEFF_INDEX[key]] += value
    result = [constants[anchor] * row - constants[i] * homogeneous[anchor]
              for i, row in enumerate(homogeneous) if i != anchor]
    if angle_rank == 2:
        quartic_parts = np.zeros((3, len(COEFF_EXP)))
        for exponent, value in zip(EXPONENTS, coefficients[3]):
            degree = sum(exponent)
            if degree not in (0, 2, 4):
                if abs(value) > 1e-14:
                    raise ValueError("depth polynomial has odd degree")
                continue
            key = tuple(power for j, power in enumerate(exponent) if j != chart)
            quartic_parts[degree // 2, COEFF_INDEX[key]] += value
        c = constants[anchor]
        h = homogeneous[anchor]
        result.append(c*c*quartic_parts[2] - c*multiply(h, quartic_parts[1])
                      + quartic_parts[0, ZERO]*multiply(h, h))
    result = np.asarray(result)
    result /= np.max(np.abs(result), axis=1)[:, None]
    return result, homogeneous[anchor], constants[anchor], anchor


@dataclass
class ProjectiveTemplate:
    shape: tuple
    degree: int
    pivot: np.ndarray
    free: np.ndarray
    products: np.ndarray
    dest: np.ndarray
    source: np.ndarray
    anchor: int
    chart: int
    basis: np.ndarray


def compile_template(coefficients, angle_rank, chart=3, anchor=None):
    values, _, _, anchor = projective_coefficients(coefficients, angle_rank, chart, anchor)
    degrees = (2, 2, 4) if angle_rank == 2 else (2, 2, 2)
    degree, quotient = (6, 16) if angle_rank == 2 else (4, 8)
    columns = monomials(degree)
    lookup = {e: i for i, e in enumerate(columns)}
    row_descriptors = [(equation, multiplier) for equation, d in enumerate(degrees)
                       for multiplier in monomials(degree - d)]
    matrix = np.zeros((len(row_descriptors), len(columns)))
    all_dest, all_source = [], []
    for row, (equation, multiplier) in enumerate(row_descriptors):
        for coefficient, exponent in enumerate(COEFF_EXP):
            if sum(exponent) > degrees[equation]:
                continue
            column = lookup[tuple(x+y for x, y in zip(multiplier, exponent))]
            matrix[row, column] = values[equation, coefficient]
            all_dest.append((row, column))
            all_source.append(equation * len(COEFF_EXP) + coefficient)
    norms = np.linalg.norm(matrix, axis=1)
    normalized = matrix / norms[:, None]
    _, triangular, permutation = scipy.linalg.qr(normalized.T, pivoting=True, mode="economic")
    rank = len(columns) - quotient
    measured_rank = np.count_nonzero(abs(np.diag(triangular)) > 1e-10)
    if measured_rank != rank:
        raise ValueError(f"projective rank {measured_rank}, expected {rank}")
    rows = permutation[:rank]
    _, pivot, _ = _ordered_rref(matrix[rows], 1e-10)
    if len(pivot) != rank:
        raise ValueError("projective RREF rank mismatch")
    free = np.array([i for i in range(len(columns)) if i not in set(pivot)])
    basis = np.array([columns[i] for i in free])
    products = np.array([[lookup[tuple(power+(j==variable) for j, power in enumerate(e))]
                          for e in basis] for variable in range(3)])
    row_map = {int(original): k for k, original in enumerate(rows)}
    dest, source = [], []
    for (row, column), src in zip(all_dest, all_source):
        if row in row_map:
            dest.append(row_map[row] * len(columns) + column)
            source.append(src)
    return ProjectiveTemplate((rank, len(columns)), degree, pivot, free, products,
                              np.array(dest), np.array(source), anchor, chart, basis)


def solve_projective(coefficients, angle_rank, template):
    values, h, c, _ = projective_coefficients(coefficients, angle_rank, template.chart, template.anchor)
    rows, columns = template.shape
    matrix = np.zeros((rows, columns))
    matrix.ravel()[template.dest] = values.ravel()[template.source]
    matrix /= np.linalg.norm(matrix, axis=1)[:, None]
    representation = scipy.linalg.solve(matrix[:, template.pivot], -matrix[:, template.free], check_finite=False)
    quotient = len(template.free)
    relations = np.zeros((columns, quotient))
    relations[template.pivot] = representation
    relations[template.free] = np.eye(quotient)
    actions = relations[template.products]
    _, vectors = np.linalg.eig(np.einsum("i,ijk->jk", [0.31, -0.73, 1.13], actions))
    ratios = np.sum(vectors.conj()[None] * (actions @ vectors), axis=1).T
    ratios /= np.sum(abs(vectors)**2, axis=0)[:, None]
    eval_h = np.prod(ratios[:, None, :] ** np.asarray(COEFF_EXP)[None], axis=2) @ h
    scale = np.sqrt((-c / eval_h).astype(complex))
    depths = np.empty((quotient, 4), complex)
    depths[:, template.chart] = scale
    depths[:, [i for i in range(4) if i != template.chart]] = ratios * scale[:, None]
    return np.concatenate((depths, -depths))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=272)
    parser.add_argument("--random", type=int, default=0)
    parser.add_argument("--seed", type=int, default=20260929)
    parser.add_argument("--output", type=Path, default=Path(__file__).parent / "output" / "projective_experiment.json")
    args = parser.parse_args()
    bank = FixedTemplateBank()
    rng = np.random.default_rng(20260928)
    compiled = {}
    records = []
    for index, fixture in enumerate(cases(args.random, args.seed)[:args.limit]):
        system, target, _ = system_and_target(fixture)
        reference, details = solve_fixed_template_full(system, bank=bank)
        plan = next(plan for plan in bank.plans(system) if plan.omitted == details.omitted_equation and
                    plan.permutation == details.permutation and plan.signature ==
                    next(t["signature"] for t in bank.metadata["templates"] if t["id"] == details.template_id))
        coeff, depth = reduced_coefficients(system, plan)
        record = dict(index=index, signature=plan.signature, angle_rank=plan.angle_rank)
        try:
            if plan.signature not in compiled:
                training = training_system([ref.index for ref in fixture.corner_refs], rng)
                train_plan = next(p for p in bank.plans(training) if p.signature == plan.signature)
                train_coeff, _ = reduced_coefficients(training, train_plan)
                compiled[plan.signature] = compile_template(train_coeff, plan.angle_rank)
            template = compiled[plan.signature]
            scaled_depths = solve_projective(coeff, plan.angle_rank, template)
            roots, residuals = _recover_and_polish(system, plan, scaled_depths, depth, 16.0)
            error = set_error(roots, reference.roots)
            gt = np.min(np.linalg.norm(roots-target, axis=1)/(1+np.linalg.norm(target)))
            record.update(ok=bool(error < 1e-7 and len(roots) == 32 and np.max(residuals) < 1e-7),
                          shape=template.shape, root_count=len(roots), error=error,
                          gt_error=float(gt), residual=float(np.max(residuals)))
        except (ValueError, RuntimeError, np.linalg.LinAlgError) as error:
            record.update(ok=False, error=str(error))
        records.append(record)
        if not record["ok"] or index % 68 == 0:
            print(json.dumps(record), flush=True)
    summary = dict(cases=len(records), passed=sum(r["ok"] for r in records),
                   templates={k: dict(shape=t.shape, basis=t.basis.tolist(), anchor=t.anchor,
                                      chart=t.chart) for k, t in compiled.items()})
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(dict(summary=summary, records=records), indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
