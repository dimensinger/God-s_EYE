"""Independent correctness check for the C Newton kernel (not a solve benchmark)."""
from __future__ import annotations

import argparse
import ctypes
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from benchmark_cube_2x2_fixed_templates import cases, set_error, system_and_target
from cube_2x2_fixed_template import (
    FixedTemplateBank, QUADRATIC_EXP, _solve_template, reduced_coefficients,
    solve_fixed_template_full,
)


class Diagnostics(ctypes.Structure):
    _fields_ = [("iterations", ctypes.c_int32), ("failed_root", ctypes.c_int32),
                ("relative_step", ctypes.c_double), ("max_residual", ctypes.c_double),
                ("min_separation", ctypes.c_double)]


def load_kernel(path):
    library = ctypes.CDLL(str(Path(path).resolve()))
    function = library.cube_polish
    doubles = np.ctypeslib.ndpointer(dtype=np.float64, flags="C_CONTIGUOUS")
    integers = np.ctypeslib.ndpointer(dtype=np.int32, flags="C_CONTIGUOUS")
    function.argtypes = [doubles, doubles, doubles, integers, doubles, ctypes.c_double,
                         doubles, ctypes.POINTER(Diagnostics)]
    function.restype = ctypes.c_int
    return library, function


def recover_initial(system, plan, coefficients, depth, bank, template, scale=16.0):
    scaled_depths, _, _ = _solve_template(coefficients, bank, template)
    monomials = np.prod(scaled_depths[:, None, :] ** np.asarray(QUADRATIC_EXP)[None, :, :], axis=2)
    angles = (monomials @ depth.T) @ plan.recovery.T
    if plan.angle_rank == 1:
        radius = np.sqrt((1.0 - np.sum(angles * angles, axis=1)).astype(complex))
        angles = np.stack([angles + radius[:, None] * plan.angle_null,
                           angles - radius[:, None] * plan.angle_null], axis=1).reshape(-1, 2)
        scaled_depths = np.repeat(scaled_depths, 2, axis=0)
    roots = np.empty((32, 6), dtype=np.complex128)
    roots[:, list(plan.permutation)] = scaled_depths * scale
    roots[:, 4:] = angles
    return roots


def call_kernel(function, system, plan, roots, tolerance=1e-7, keep=None):
    roots = np.ascontiguousarray(roots, dtype=np.complex128).copy()
    residuals = np.empty(32, dtype=np.float64)
    diagnostics = Diagnostics()
    keep = np.asarray(plan.equations if keep is None else keep, dtype=np.int32)
    status = function(np.ascontiguousarray(system.quadratic),
                      np.ascontiguousarray(system.linear), np.ascontiguousarray(system.constant),
                      keep, roots.view(np.float64), tolerance, residuals, ctypes.byref(diagnostics))
    return status, roots, residuals, diagnostics


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--library", required=True, type=Path)
    parser.add_argument("--random", type=int, default=0)
    parser.add_argument("--seed", type=int, default=20261019)
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    library, function = load_kernel(args.library)
    bank = FixedTemplateBank()
    errors, residual_errors, iterations = [], [], []
    special_checks_done = False
    for fixture in cases(args.random, args.seed)[:args.limit]:
        system, target, _ = system_and_target(fixture)
        try:
            expected, details = solve_fixed_template_full(system, bank=bank)
        except RuntimeError as error:
            raise RuntimeError(f"Python reference failed before native comparison: {fixture.label}") from error
        template = next(t for t in bank.metadata["templates"] if t["id"] == details.template_id)
        plan = next(p for p in bank.plans(system) if p.permutation == details.permutation
                    and p.omitted == details.omitted_equation and p.signature == template["signature"])
        coefficients, depth = reduced_coefficients(system, plan)
        initial = recover_initial(system, plan, coefficients, depth, bank, template)
        status, actual, residuals, diag = call_kernel(function, system, plan, initial)
        if status != 0:
            raise AssertionError((fixture.label, status, diag.iterations, diag.relative_step, diag.max_residual))
        error = set_error(actual, expected.roots)
        assert error < 1e-7, (fixture.label, error)
        keep = list(plan.equations) + [6]
        evaluated = np.array([np.max(np.abs(system.evaluate(root)[keep])) for root in actual])
        residual_error = np.max(np.abs(evaluated - residuals))
        assert np.max(evaluated) < 1e-7, (fixture.label, np.max(evaluated))
        assert np.min(np.linalg.norm(actual-target, axis=1) / (1+np.linalg.norm(target))) < 1e-7
        errors.append(float(error))
        residual_errors.append(float(residual_error))
        iterations.append(diag.iterations)
        if not special_checks_done:
            duplicate = expected.roots.copy()
            duplicate[1] = duplicate[0]
            assert call_kernel(function, system, plan, duplicate)[0] == 6
            nonfinite = expected.roots.copy()
            nonfinite[0, 0] = np.nan
            assert call_kernel(function, system, plan, nonfinite)[0] == 3
            assert call_kernel(function, system, plan, expected.roots, keep=[0]*5)[0] == 1
            assert call_kernel(function, system, plan, expected.roots, tolerance=-1)[0] == 1
            assert call_kernel(function, system, plan, np.zeros((32, 6), dtype=complex))[0] == 2
            special_checks_done = True
    print(json.dumps(dict(cases=len(errors), max_set_error=max(errors, default=0),
                         max_residual_reporting_difference=max(residual_errors, default=0),
                         iterations_min=min(iterations, default=0), iterations_max=max(iterations, default=0),
                         invalid_input_checks=special_checks_done), indent=2))


if __name__ == "__main__":
    main()
