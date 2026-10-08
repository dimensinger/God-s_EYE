"""固定 Macaulay 模板在线求解；模板生成、QR 和 RREF 仅存在于离线工具。"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import hashlib
import itertools
import json
from pathlib import Path
import warnings

import numpy as np
import scipy.linalg

from cube_2x2_action_matrix import ActionMatrixDiagnostics, ActionMatrixResult
from cube_pnp_polynomial import QuadraticPolynomialSystem


PAIR_ORDER = tuple(itertools.combinations(range(4), 2))
PERMUTATIONS = tuple(itertools.permutations(range(4)))
EXPONENTS = tuple(sorted(
    (e for e in itertools.product(range(5), repeat=4) if sum(e) <= 4),
    key=lambda e: (sum(e), e),
))
EXP_INDEX = {e: i for i, e in enumerate(EXPONENTS)}
QUADRATIC_EXP = tuple(e for e in EXPONENTS if sum(e) <= 2)
PRODUCT_INDEX = np.array([
    [EXP_INDEX[tuple(a + b for a, b in zip(e, f))] for f in QUADRATIC_EXP]
    for e in QUADRATIC_EXP
])
DEFAULT_BANK = Path(__file__).with_name("reference") / "cube_2x2_fixed_templates.npz"


@dataclass(frozen=True)
class ReductionPlan:
    permutation: tuple[int, ...]
    equations: tuple[int, ...]
    omitted: int
    angle_rank: int
    null_rows: np.ndarray
    recovery: np.ndarray
    angle_null: np.ndarray | None
    support: np.ndarray
    signature: str


@dataclass(frozen=True)
class FixedDiagnostics:
    template_id: str
    attempts: int
    omitted_equation: int
    permutation: tuple[int, ...]
    linear_residual: float
    dynamic_fallback: bool = False


def _signature(support: np.ndarray, rank: int) -> str:
    return hashlib.sha256(bytes([rank]) + support.tobytes()).hexdigest()[:16]


def _depth_coefficients(system, equations, permutation, scale):
    quadratic = system.quadratic[np.array(equations), :4, :4]
    quadratic = quadratic[:, permutation, :][:, :, permutation]
    result = np.zeros((5, len(QUADRATIC_EXP)))
    result[:, 0] = system.constant[list(equations)]
    for i in range(4):
        for j in range(i, 4):
            exponent = [0] * 4
            exponent[i] += 1
            exponent[j] += 1
            value = quadratic[:, i, j]
            if i != j:
                value = value + quadratic[:, j, i]
            result[:, EXP_INDEX[tuple(exponent)]] = value * scale**2
    return result


@lru_cache(maxsize=2048)
def _geometry_plans(linear_values: tuple, constants: tuple) -> tuple[ReductionPlan, ...]:
    """只根据模型方程生成规范置换；不使用像素、真值或 fixture 身份。

    小型角度块用显式二阶行列式处理。绝不调用 SVD/QR 或消元选行。
    对深度系统的模板路由只使用其结构支撑签名。
    """
    linear = np.asarray(linear_values).reshape(6, 2)
    plans = []
    # 通用射线交叉系数仅用于结构支撑，实际系数在 solve 中装配。
    generic_q = np.zeros((7, 6, 6))
    for k, (i, j) in enumerate(PAIR_ORDER):
        generic_q[k, i, i] = generic_q[k, j, j] = 1.0
        generic_q[k, i, j] = generic_q[k, j, i] = -0.371
    generic = QuadraticPolynomialSystem(generic_q, np.zeros((7, 6)),
                                        np.r_[constants, -1.0], ())
    for permutation in PERMUTATIONS:
        equation_order = tuple(PAIR_ORDER.index(tuple(sorted((permutation[i], permutation[j]))))
                               for i, j in PAIR_ORDER)
        for omit in range(6):
            equations = tuple(e for k, e in enumerate(equation_order) if k != omit)
            angle = linear[list(equations)]
            determinants = [(abs(np.linalg.det(angle[[i, j]])), i, j)
                            for i, j in itertools.combinations(range(5), 2)]
            determinant, i, j = max(determinants)
            recovery = np.zeros((2, 5))
            if determinant > 1e-10:
                rank = 2
                inverse = np.linalg.inv(angle[[i, j]])
                recovery[:, [i, j]] = -inverse
                remaining = [k for k in range(5) if k not in (i, j)]
                null_rows = np.eye(5)[remaining]
                null_rows[:, [i, j]] -= angle[remaining] @ inverse
                angle_null = None
            else:
                norms = np.sum(angle * angle, axis=1)
                i = int(np.argmax(norms))
                if norms[i] < 1e-20:
                    continue
                rank = 1
                recovery[:, i] = -angle[i] / norms[i]
                remaining = [k for k in range(5) if k != i]
                null_rows = np.eye(5)[remaining]
                null_rows[:, i] -= angle[remaining] @ angle[i] / norms[i]
                angle_null = np.array([-angle[i, 1], angle[i, 0]]) / np.sqrt(norms[i])
            structural = null_rows @ _depth_coefficients(generic, equations, permutation, 1.0)
            masks = np.abs(structural) > 1e-12
            order = sorted(range(len(masks)), key=lambda k: masks[k].tobytes())
            null_rows = null_rows[order]
            support = np.zeros((4, len(EXPONENTS)), dtype=bool)
            support[:len(order), :len(QUADRATIC_EXP)] = masks[order]
            if rank == 2:
                # Quartic support union: constant and products of degree-0/2 terms.
                even = [e for e in QUADRATIC_EXP if sum(e) in (0, 2)]
                for e in even:
                    for f in even:
                        support[3, EXP_INDEX[tuple(a + b for a, b in zip(e, f))]] = True
            plans.append(ReductionPlan(permutation, equations, equation_order[omit], rank,
                                       null_rows, recovery, angle_null, support,
                                       _signature(support, rank)))
    # Lexicographic support canonicalization, not a fixture-dependent dispatch table.
    plans.sort(key=lambda p: (-p.angle_rank, p.support.tobytes(), p.permutation, p.omitted))
    return tuple(plans)


def _geometry_key(system) -> tuple:
    if system.quadratic.shape != (7, 6, 6):
        raise ValueError("a full 7x6 corner quotient system is required")
    if not (np.all(np.isfinite(system.quadratic)) and
            np.all(np.isfinite(system.linear)) and np.all(np.isfinite(system.constant))):
        raise ValueError("non-finite polynomial coefficients")
    expected_circle = np.zeros((6, 6))
    expected_circle[4, 4] = expected_circle[5, 5] = 1.0
    if (np.any(system.linear[:, :4]) or np.any(system.quadratic[:6, 4:, :]) or
            np.any(system.quadratic[:6, :, 4:]) or np.any(system.linear[6]) or
            not np.array_equal(system.quadratic[6], expected_circle) or system.constant[6] != -1):
        raise ValueError("expected normalized distance equations and c^2+s^2=1")
    for k, (i, j) in enumerate(PAIR_ORDER):
        block = system.quadratic[k, :4, :4]
        if block[i, i] != 1 or block[j, j] != 1 or np.count_nonzero(block) > 4:
            raise ValueError("distance equations must use PAIR_ORDER and unit bearing depths")
    return tuple(system.linear[:6, 4:6].ravel()) + tuple(system.constant[:6])


def reduction_plans(system) -> tuple[ReductionPlan, ...]:
    key = _geometry_key(system)
    return _geometry_plans(key[:12], key[12:])


def reduced_coefficients(system, plan: ReductionPlan, scale=16.0):
    depth = _depth_coefficients(system, plan.equations, plan.permutation, scale)
    coefficients = np.zeros((4, len(EXPONENTS)))
    coefficients[:len(plan.null_rows), :len(QUADRATIC_EXP)] = plan.null_rows @ depth
    if plan.angle_rank == 2:
        angles = plan.recovery @ depth
        coefficients[3] = np.bincount(PRODUCT_INDEX.ravel(),
                                     weights=(angles.T @ angles).ravel(),
                                     minlength=len(EXPONENTS))
        coefficients[3, 0] -= 1.0
    coefficients /= np.max(np.abs(coefficients), axis=1)[:, None]
    return coefficients, depth


class FixedTemplateBank:
    """加载离线冻结的行、列、基和稀疏装配索引；不在在线路径训练。"""

    def __init__(self, path=DEFAULT_BANK):
        with np.load(path, allow_pickle=False) as data:
            self.metadata = json.loads(str(data["metadata"]))
            self.arrays = {key: data[key] for key in data.files if key not in ("metadata", "geometry_routes")}
            routes = json.loads(str(data["geometry_routes"])) if "geometry_routes" in data else []
        if self.metadata["format_version"] != 3:
            raise ValueError("unsupported fixed template format")
        self.by_signature = {}
        for template in self.metadata["templates"]:
            self.by_signature.setdefault(template["signature"], []).append(template)
        self.priority = {signature: i for i, signature in
                         enumerate(self.metadata.get("signature_order", self.by_signature))}
        self.geometry_routes = {}
        for key, entries in routes:
            plans = []
            for entry in entries:
                entry["permutation"] = tuple(entry["permutation"])
                entry["equations"] = tuple(entry["equations"])
                for name in ("null_rows", "recovery", "angle_null"):
                    if entry[name] is not None:
                        entry[name] = np.asarray(entry[name])
                entry["support"] = self.arrays["support_" + entry["signature"]]
                plans.append(ReductionPlan(**entry))
            self.geometry_routes[tuple(key)] = tuple(sorted(
                plans, key=lambda p: self.priority.get(p.signature, 10000)))

    def array(self, template, name):
        return self.arrays[template["id"] + "_" + name]

    def plans(self, system):
        key = _geometry_key(system)
        if key in self.geometry_routes:
            return self.geometry_routes[key]
        # 非标准模型系数可以尝试同一支撑模板；仍无动态 Macaulay/QR/RREF。
        return tuple(sorted(_geometry_plans(key[:12], key[12:]),
                            key=lambda p: self.priority.get(p.signature, 10000)))


@lru_cache(maxsize=1)
def default_bank():
    return FixedTemplateBank()


def _solve_template(coefficients, bank, template):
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
    # Stored multiplication targets have shape (4, quotient); rows are evaluations.
    actions_t = relations[bank.array(template, "products")]
    weights = np.array([0.31, -0.73, 1.13, 0.47])
    _, vectors = np.linalg.eig(np.einsum("i,ijk->jk", weights, actions_t))
    roots = np.sum(vectors.conj()[None, :, :] * (actions_t @ vectors), axis=1).T
    roots /= np.sum(np.abs(vectors)**2, axis=0)[:, None]
    pivots = np.asarray(pivots)
    diag = ActionMatrixDiagnostics(
        template["degree"], rows, columns, len(pivot), quotient,
        template["basis_max_degree"], float(np.min(pivots)),
        float(np.max(pivots) / np.min(pivots)), template["basis_signature"],
    )
    return roots, diag, linear_residual


def _recover_and_polish(system, plan, scaled_depths, depth_coefficients, scale):
    monomials = np.zeros((len(scaled_depths), len(QUADRATIC_EXP)), dtype=complex)
    monomials[:, 0] = 1.0
    for i in range(4):
        for j in range(i, 4):
            exponent = [0] * 4
            exponent[i] += 1
            exponent[j] += 1
            monomials[:, EXP_INDEX[tuple(exponent)]] = scaled_depths[:, i] * scaled_depths[:, j]
    angles = (monomials @ depth_coefficients.T) @ plan.recovery.T
    if plan.angle_rank == 1:
        radius = np.sqrt((1.0 - np.sum(angles * angles, axis=1)).astype(complex))
        angles = np.stack([angles + radius[:, None] * plan.angle_null,
                           angles - radius[:, None] * plan.angle_null], axis=1).reshape(-1, 2)
        scaled_depths = np.repeat(scaled_depths, 2, axis=0)
    roots = np.empty((len(scaled_depths), 6), dtype=complex)
    roots[:, list(plan.permutation)] = scaled_depths * scale
    roots[:, 4:] = angles
    keep = list(plan.equations) + [6]
    q, linear, constant = system.quadratic[keep], system.linear[keep], system.constant[keep]
    for _ in range(12):
        residual = np.einsum("bi,kij,bj->bk", roots, q, roots) + roots @ linear.T + constant
        jacobian = 2.0 * np.einsum("kij,bj->bki", q, roots) + linear
        delta = np.linalg.solve(jacobian, residual[..., None])[..., 0]
        roots -= delta
        relative_step = np.max(np.linalg.norm(delta, axis=1) / (1 + np.linalg.norm(roots, axis=1)))
        if relative_step < 1e-12:
            break
    residual = np.einsum("bi,kij,bj->bk", roots, q, roots) + roots @ linear.T + constant
    if relative_step > 1e-8:
        raise RuntimeError("root refinement did not converge")
    return roots, np.max(np.abs(residual), axis=1)


def solve_fixed_template_full(system, *, bank=None, depth_scale=16.0,
                              residual_tolerance=1e-7):
    """返回全部32复根；固定模板失败显式报错，不静默调用动态求解器。"""
    if not np.isfinite(depth_scale) or depth_scale <= 0:
        raise ValueError("depth_scale must be positive and finite")
    if not np.isfinite(residual_tolerance) or residual_tolerance <= 0:
        raise ValueError("residual_tolerance must be positive and finite")
    bank = default_bank() if bank is None else bank
    failures = []
    attempts = 0
    plans = bank.plans(system)
    for plan in plans:
        templates = bank.by_signature.get(plan.signature, ())
        if not templates:
            continue
        coefficients, depth = reduced_coefficients(system, plan, depth_scale)
        if np.max(np.abs(coefficients[~plan.support]), initial=0.0) > 1e-10:
            continue
        for template in templates:
            attempts += 1
            try:
                depths, diagnostics, linear_residual = _solve_template(coefficients, bank, template)
                roots, residuals = _recover_and_polish(system, plan, depths, depth, depth_scale)
                # Residuals alone do not detect Newton convergence to duplicate roots.
                distances = np.linalg.norm(roots[:, None] - roots[None, :], axis=2)
                scales = 1.0 + np.maximum(np.linalg.norm(roots, axis=1)[:, None],
                                         np.linalg.norm(roots, axis=1)[None, :])
                np.fill_diagonal(distances, np.inf)
                if (len(roots) != 32 or not np.all(np.isfinite(roots)) or
                        np.max(residuals) > residual_tolerance or
                        np.min(distances / scales) < 1e-9):
                    raise RuntimeError("root count, separation or square residual failed")
                return ActionMatrixResult(roots, residuals, diagnostics), FixedDiagnostics(
                    template["id"], attempts, plan.omitted, plan.permutation, linear_residual)
            except (np.linalg.LinAlgError, RuntimeError, ValueError) as error:
                failures.append(f"{template['id']}/omit={plan.omitted}: {error}")
    raise RuntimeError(f"fixed templates exhausted ({attempts} attempts): " + "; ".join(failures[-6:]))


def solve_fixed_or_dynamic_full(system, **options):
    """开发期显式回退入口；严格在线验收应直接使用 solve_fixed_template_full。"""
    try:
        return solve_fixed_template_full(system, **options)
    except RuntimeError:
        from cube_2x2_action_matrix import solve_action_matrix_full
        result, omitted, _, attempts = solve_action_matrix_full(
            system, depth_scale=options.get("depth_scale", 16.0),
            residual_tolerance=options.get("residual_tolerance", 1e-7))
        return result, FixedDiagnostics("dynamic", attempts, omitted, (0, 1, 2, 3),
                                        float("nan"), dynamic_fallback=True)
