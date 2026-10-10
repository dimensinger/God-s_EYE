"""Fixed three-variable depth-ratio solver, retaining all 32 complex roots.

Templates, pivots, bases and chart order are generated offline.  The optional
native kernel performs Newton refinement and the same acceptance checks as the
Python implementation; no online template generation or QR/RREF is used.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import itertools
import json
from pathlib import Path

import numpy as np
import scipy.linalg

from cube_2x2_action_matrix import ActionMatrixDiagnostics, ActionMatrixResult
from cube_2x2_fixed_template import (EXP_INDEX, EXPONENTS, PRODUCT_INDEX,
    PAIR_ORDER, FixedDiagnostics, FixedTemplateBank, QUADRATIC_EXP, _recover_and_polish,
    solve_fixed_template_full)


COEFF_EXP = tuple(sorted((e for e in itertools.product(range(5), repeat=3)
                         if sum(e) <= 4), key=lambda e: (sum(e), e), reverse=True))
COEFF_INDEX = {e: i for i, e in enumerate(COEFF_EXP)}
EXP2 = COEFF_EXP[-10:]
PRODUCT = np.array([[COEFF_INDEX[tuple(a+b for a, b in zip(e, f))]
                     for f in EXP2] for e in EXP2]).ravel()
GATHER2 = []
GATHER4 = []
for _chart in range(4):
    for _degree, _exps, _output in ((2, EXP2, GATHER2), (4, COEFF_EXP, GATHER4)):
        _indices = []
        for _e in _exps:
            _full = list(_e)
            _full.insert(_chart, _degree-sum(_e))
            _indices.append(EXP_INDEX[tuple(_full)])
        _output.append(np.asarray(_indices))
EVAL_PAIRS = []
for _e in EXP2:
    _pair = [i for i, power in enumerate(_e) for _ in range(power)]
    EVAL_PAIRS.append((_pair + [3, 3])[:2])
EVAL_PAIRS = np.asarray(EVAL_PAIRS)
DEPTH_PAIRS = np.asarray(list(itertools.combinations_with_replacement(range(4), 2)))
DEPTH_DEST = np.asarray([EXP_INDEX[tuple(int(k == i)+int(k == j) for k in range(4))]
                         for i, j in DEPTH_PAIRS])
DEFAULT_PATH = Path(__file__).with_name("reference") / "cube_2x2_projective_templates.npz"
_Q_ALLOWED = np.zeros((7, 6, 6), bool)
_Q_DIAGONAL = np.zeros((7, 6, 6), bool)
for _k, (_i, _j) in enumerate(PAIR_ORDER):
    _Q_ALLOWED[_k, _i, _i] = _Q_ALLOWED[_k, _j, _j] = True
    _Q_ALLOWED[_k, _i, _j] = _Q_ALLOWED[_k, _j, _i] = True
    _Q_DIAGONAL[_k, _i, _i] = _Q_DIAGONAL[_k, _j, _j] = True
_Q_ALLOWED[6, 4, 4] = _Q_ALLOWED[6, 5, 5] = True
_Q_DIAGONAL[6, 4, 4] = _Q_DIAGONAL[6, 5, 5] = True
_Q_FORBIDDEN = ~_Q_ALLOWED


class GeometryBank(FixedTemplateBank):
    def plans(self, system):
        q, linear, constant = system.quadratic, system.linear, system.constant
        if q.shape != (7, 6, 6) or linear.shape != (7, 6) or constant.shape != (7,):
            raise ValueError("a full 7x6 corner quotient system is required")
        if not (np.isfinite(q).all() and np.isfinite(linear).all() and np.isfinite(constant).all()):
            raise ValueError("non-finite polynomial coefficients")
        if (np.any(q[_Q_FORBIDDEN]) or np.any(q[_Q_DIAGONAL] != 1) or
                np.any(linear[:, :4]) or np.any(linear[6]) or constant[6] != -1):
            raise ValueError("expected normalized PAIR_ORDER distance equations and c^2+s^2=1")
        key = tuple(linear[:6, 4:6].ravel())+tuple(constant[:6])
        plans = self.geometry_routes.get(key)
        return plans if plans is not None else super().plans(system)


@dataclass
class Template:
    record: dict
    pivot: np.ndarray
    free: np.ndarray
    products: np.ndarray
    dest: np.ndarray
    source: np.ndarray
    basis: np.ndarray
    ratio_sources: tuple | None = None
    ratio_targets: tuple | None = None
    basis_degree: int = 0


class ProjectiveTemplateBank:
    def __init__(self, path=DEFAULT_PATH, geometry_bank=None):
        self.geometry = GeometryBank() if geometry_bank is None else geometry_bank
        self.by_signature = {}
        with np.load(path, allow_pickle=False) as data:
            self.metadata = json.loads(str(data["metadata"]))
            if self.metadata["format_version"] != 1:
                raise ValueError("unsupported projective template format")
            for record in self.metadata["templates"]:
                arrays = {name: data[record["id"]+"_"+name] for name in
                          ("pivot", "free", "products", "dest", "source", "basis")}
                template = Template(record, **arrays)
                lookup = {tuple(e): i for i, e in enumerate(template.basis)}
                sources, targets = [], []
                for variable in range(3):
                    pairs = [(i, lookup[tuple(int(power)+(k == variable) for k, power in enumerate(e))])
                             for i, e in enumerate(template.basis)
                             if tuple(int(power)+(k == variable) for k, power in enumerate(e)) in lookup]
                    sources.append(np.asarray([p[0] for p in pairs]))
                    targets.append(np.asarray([p[1] for p in pairs]))
                template.ratio_sources, template.ratio_targets = tuple(sources), tuple(targets)
                template.basis_degree = int(np.max(np.sum(template.basis, axis=1)))
                self.by_signature.setdefault(record["signature"], []).append(template)


@lru_cache(maxsize=1)
def default_bank():
    return ProjectiveTemplateBank()


def reduced_coefficients(system, plan, scale=16.0):
    """Assemble the same four-variable polynomials through fixed gather maps."""
    equations = np.asarray(plan.equations)
    permutation = np.asarray(plan.permutation)
    i, j = permutation[DEPTH_PAIRS[:, 0]], permutation[DEPTH_PAIRS[:, 1]]
    quadratic = system.quadratic[equations[:, None], i, j]
    quadratic += system.quadratic[equations[:, None], j, i] * (i != j)
    depth = np.zeros((5, len(QUADRATIC_EXP)))
    depth[:, 0] = system.constant[equations]
    depth[:, DEPTH_DEST] = quadratic*scale**2
    coefficients = np.zeros((4, len(EXPONENTS)))
    coefficients[:len(plan.null_rows), :len(QUADRATIC_EXP)] = plan.null_rows @ depth
    if plan.angle_rank == 2:
        angles = plan.recovery @ depth
        coefficients[3] = np.bincount(PRODUCT_INDEX.ravel(),
            weights=(angles.T @ angles).ravel(), minlength=len(EXPONENTS))
        coefficients[3, 0] -= 1.0
    coefficients /= np.max(abs(coefficients), axis=1)[:, None]
    return coefficients, depth


def projective_coefficients(coefficients, angle_rank, chart, anchor):
    """Vectorized homogeneous coefficient maps; no numerical choice of support."""
    count = 3 if angle_rank == 2 else 4
    constants = coefficients[:count, 0]
    c = constants[anchor]
    if abs(c) < 1e-15:
        raise np.linalg.LinAlgError("zero scale-recovery anchor")
    homogeneous = coefficients[:count, GATHER2[chart]]
    h = homogeneous[anchor]
    other = [i for i in range(count) if i != anchor]
    values = np.zeros((3, 35))
    values[:count-1, -10:] = c*homogeneous[other] - constants[other, None]*h
    if angle_rank == 2:
        f2 = coefficients[3, GATHER2[chart]]
        product = np.outer(h, -c*f2 + coefficients[3, 0]*h)
        values[2] = c*c*coefficients[3, GATHER4[chart]] + np.bincount(
            PRODUCT, weights=product.ravel(), minlength=35)
    norms = np.max(np.abs(values), axis=1)
    if np.any(norms == 0):
        raise np.linalg.LinAlgError("zero projective polynomial")
    values /= norms[:, None]
    return values, h, c


def solve_depths(coefficients, plan, template):
    record = template.record
    values, h, c = projective_coefficients(coefficients, plan.angle_rank,
                                           record["chart"], record["anchor"])
    rows, columns = record["shape"]
    matrix = np.zeros((rows, columns))
    matrix.ravel()[template.dest] = values.ravel()[template.source]
    norms = np.linalg.norm(matrix, axis=1)
    if np.any(norms == 0):
        raise np.linalg.LinAlgError("zero projective template row")
    matrix /= norms[:, None]
    left = np.asfortranarray(matrix[:, template.pivot])
    right = -matrix[:, template.free]
    lu, swaps, info = scipy.linalg.lapack.dgetrf(left)
    if info:
        raise np.linalg.LinAlgError("singular fixed projective pivot block")
    representation, info = scipy.linalg.lapack.dgetrs(lu, swaps, right)
    if info:
        raise np.linalg.LinAlgError("projective triangular solve failed")
    linear_residual = float(np.max(abs(left @ representation-right)) /
                            (1+np.max(abs(representation))))
    if not np.all(np.isfinite(representation)) or linear_residual > 1e-8:
        raise np.linalg.LinAlgError("projective elimination residual failed")
    quotient = len(template.free)
    relations = np.zeros((columns, quotient))
    relations[template.pivot] = representation
    relations[template.free] = np.eye(quotient)
    actions = relations[template.products]
    action = .31*actions[0] - .73*actions[1] + 1.13*actions[2]
    _, vectors = np.linalg.eig(action)
    # Multiplication eigenvectors evaluate the quotient basis. Adjacent basis
    # monomials give redundant v[x_i*m] = x_i*v[m] equations; their least-squares
    # ratio avoids dividing by a potentially tiny constant-basis coordinate.
    ratios = np.empty((quotient, 3), complex)
    for variable in range(3):
        source = vectors[template.ratio_sources[variable]]
        denominator = np.sum(abs(source)**2, axis=0)
        if np.min(denominator) < 1e-24:
            raise np.linalg.LinAlgError("projective eigenvector ratio chart is singular")
        ratios[:, variable] = np.sum(source.conj()*vectors[template.ratio_targets[variable]],
                                      axis=0)/denominator
    z = np.empty((quotient, 4), complex)
    z[:, :3], z[:, 3] = ratios, 1
    eval_h = (z[:, EVAL_PAIRS[:, 0]] * z[:, EVAL_PAIRS[:, 1]]) @ h
    with np.errstate(divide="raise", invalid="raise", over="raise"):
        scale = np.sqrt((-c/eval_h).astype(complex))
        depths = np.empty((quotient, 4), complex)
        chart = record["chart"]
        depths[:, chart] = scale
        depths[:, [i for i in range(4) if i != chart]] = ratios*scale[:, None]
    pivots = abs(np.diag(lu))
    diag = ActionMatrixDiagnostics(record["degree"], rows, columns, rows, quotient,
        template.basis_degree, float(np.min(pivots)),
        float(np.max(pivots)/np.min(pivots)), record["id"])
    return np.concatenate((depths, -depths)), diag, linear_residual


def recover_roots(plan, depths, depth_coefficients, depth_scale):
    monomials = np.zeros((len(depths), len(QUADRATIC_EXP)), complex)
    monomials[:, 0] = 1
    monomials[:, DEPTH_DEST] = depths[:, DEPTH_PAIRS[:, 0]]*depths[:, DEPTH_PAIRS[:, 1]]
    angles = (monomials @ depth_coefficients.T) @ plan.recovery.T
    if plan.angle_rank == 1:
        radius = np.sqrt((1-np.sum(angles*angles, axis=1)).astype(complex))
        angles = np.stack((angles + radius[:, None]*plan.angle_null,
                           angles - radius[:, None]*plan.angle_null), axis=1).reshape(-1, 2)
        depths = np.repeat(depths, 2, axis=0)
    roots = np.empty((len(depths), 6), complex)
    roots[:, list(plan.permutation)] = depths*depth_scale
    roots[:, 4:] = angles
    return roots


def solve_projective_template_full(system, *, bank=None, depth_scale=16.0,
                                   residual_tolerance=1e-7, native=True,
                                   fixed_fallback=True):
    """Solve all roots with fixed charts; native=False provides portable Python.

    fixed_fallback permits only the previously validated four-variable FIXED
    templates for exceptional chart failures.  There is no dynamic fallback.
    Diagnostics include chart/anchor, total attempts, and any fixed fallback.
    """
    if not np.isfinite(depth_scale) or depth_scale <= 0:
        raise ValueError("depth_scale must be positive and finite")
    if not np.isfinite(residual_tolerance) or residual_tolerance <= 0:
        raise ValueError("residual_tolerance must be positive and finite")
    bank = default_bank() if bank is None else bank
    if native:
        from native.cube_polish import load_kernel, polish
        load_kernel()
    attempts = 0
    failures = []
    for plan in bank.geometry.plans(system):
        templates = bank.by_signature.get(plan.signature, ())
        if not templates:
            continue
        coefficients, depth = reduced_coefficients(system, plan, depth_scale)
        if np.max(abs(coefficients[~plan.support]), initial=0.0) > 1e-10:
            continue
        for template in templates:
            attempts += 1
            try:
                depths, diagnostics, linear_residual = solve_depths(coefficients, plan, template)
                if native:
                    roots = recover_roots(plan, depths, depth, depth_scale)
                    residuals = polish(system, plan, roots, residual_tolerance)
                else:
                    roots, residuals = _recover_and_polish(system, plan, depths, depth, depth_scale)
                    norms = np.linalg.norm(roots, axis=1)
                    separation = np.linalg.norm(roots[:, None]-roots[None, :], axis=2)
                    separation /= 1+np.maximum(norms[:, None], norms[None, :])
                    np.fill_diagonal(separation, np.inf)
                    if (len(roots) != 32 or not np.all(np.isfinite(roots)) or
                            np.max(residuals) > residual_tolerance or np.min(separation) < 1e-9):
                        raise RuntimeError("root count, square residual, or separation failed")
                return ActionMatrixResult(roots, residuals, diagnostics), FixedDiagnostics(
                    template.record["id"], attempts, plan.omitted, plan.permutation, linear_residual)
            except (np.linalg.LinAlgError, RuntimeError, ValueError, FloatingPointError) as error:
                failures.append(f"{template.record['id']}/omit={plan.omitted}: {error}")
    if fixed_fallback:
        result, details = solve_fixed_template_full(system, bank=bank.geometry,
            depth_scale=depth_scale, residual_tolerance=residual_tolerance)
        return result, FixedDiagnostics("fixed4:"+details.template_id, attempts+details.attempts,
            details.omitted_equation, details.permutation, details.linear_residual)
    raise RuntimeError(f"projective templates exhausted ({attempts} attempts): "+"; ".join(failures[-6:]))
