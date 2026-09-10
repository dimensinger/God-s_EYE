"""一角度四角点系统的数值 Macaulay/action-matrix 全根原型。"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import itertools
from typing import Iterable

import numpy as np
import scipy.linalg

from cube_pnp_polynomial import QuadraticPolynomialSystem


Exponent = tuple[int, int, int, int]
Polynomial = dict[Exponent, complex]


@dataclass(frozen=True)
class ActionMatrixDiagnostics:
    macaulay_degree: int
    row_count: int
    column_count: int
    rank: int
    quotient_dimension: int
    basis_max_degree: int
    pivot_min_abs: float
    pivot_ratio: float
    basis_signature: str


@dataclass(frozen=True)
class ActionMatrixResult:
    roots: np.ndarray
    residuals: np.ndarray
    diagnostics: ActionMatrixDiagnostics


def select_square_subsystem(
    full_system: QuadraticPolynomialSystem,
) -> tuple[QuadraticPolynomialSystem, int, float]:
    """选择 cos/sin 系数最稳定的五条距离式，并保留单位圆。"""
    return _square_subsystem_candidates(full_system)[0]


def _square_subsystem_candidates(
    full_system: QuadraticPolynomialSystem,
) -> list[tuple[QuadraticPolynomialSystem, int, float]]:
    """按角度秩、稳定性和省略编号返回候选方形子系统。"""
    if full_system.quadratic.shape != (7, 6, 6):
        raise ValueError("a full 7x6 quotient system is required")
    candidates = []
    for omitted in range(6):
        keep = [index for index in range(6) if index != omitted] + [6]
        singular_values = np.linalg.svd(
            full_system.linear[keep[:5], 4:6], compute_uv=False
        )
        rank = int(np.count_nonzero(singular_values > 1e-10))
        stability = float(singular_values[rank - 1]) if rank else 0.0
        # 对称布局的奇异值理论上相同；舍入后用较大的省略编号稳定破同值。
        candidates.append((rank, round(stability, 12), omitted, keep))
    candidates.sort(reverse=True)
    if candidates[0][0] == 0:
        raise ValueError("all square subsystems are independent of the layer angle")
    result = []
    for angle_rank, stability, omitted, keep in candidates:
        if angle_rank == 0:
            continue
        result.append((QuadraticPolynomialSystem(
            quadratic=full_system.quadratic[keep].copy(),
            linear=full_system.linear[keep].copy(),
            constant=full_system.constant[keep].copy(),
            variable_names=full_system.variable_names,
        ), omitted, stability))
    return result


def solve_action_matrix_full(
    full_system: QuadraticPolynomialSystem,
    *,
    residual_tolerance: float = 1e-7,
    **solver_options,
) -> tuple[ActionMatrixResult, int, float, int]:
    """自动回退省略式，返回稳定的方形系统全部根及选择诊断。"""
    failures = []
    for attempt, (square, omitted, stability) in enumerate(
        _square_subsystem_candidates(full_system), start=1
    ):
        try:
            result = solve_action_matrix(square, **solver_options)
        except (np.linalg.LinAlgError, RuntimeError, ValueError) as error:
            failures.append(f"omit={omitted}: {error}")
            continue
        if len(result.roots) == 32 and np.max(result.residuals) <= residual_tolerance:
            return result, omitted, stability, attempt
        failures.append(
            f"omit={omitted}: max residual={np.max(result.residuals):.3e}"
        )
    raise RuntimeError("all square subsystems failed: " + "; ".join(failures))


def _monomials(max_degree: int) -> list[Exponent]:
    values = [
        exponent
        for exponent in itertools.product(range(max_degree + 1), repeat=4)
        if sum(exponent) <= max_degree
    ]
    # 高次项在前，使消元 pivot 优先覆盖边界单项式。
    return sorted(values, key=lambda item: (sum(item), item), reverse=True)


def _add_exponents(left: Exponent, right: Exponent) -> Exponent:
    return tuple(a + b for a, b in zip(left, right))  # type: ignore[return-value]


def _multiply(left: Polynomial, right: Polynomial) -> Polynomial:
    result: Polynomial = {}
    for left_exp, left_coefficient in left.items():
        for right_exp, right_coefficient in right.items():
            exponent = _add_exponents(left_exp, right_exp)
            result[exponent] = (
                result.get(exponent, 0.0) + left_coefficient * right_coefficient
            )
    return {key: value for key, value in result.items() if abs(value) > 1e-14}


def _linear_combination(
    polynomials: list[Polynomial], weights: np.ndarray, *, normalize: bool = True
) -> Polynomial:
    result: Polynomial = {}
    for weight, polynomial in zip(weights, polynomials):
        for exponent, coefficient in polynomial.items():
            result[exponent] = result.get(exponent, 0.0) + weight * coefficient
    scale = max((abs(value) for value in result.values()), default=1.0) if normalize else 1.0
    return {
        key: value / scale for key, value in result.items()
        if abs(value) > 1e-12 * scale
    }


def eliminate_angle_variables(
    system: QuadraticPolynomialSystem,
    *,
    depth_scale: float = 1.0,
) -> tuple[list[Polynomial], np.ndarray, np.ndarray]:
    """把五条距离式化为深度上的三个二次式和一个四次式。"""
    if system.quadratic.shape != (6, 6, 6):
        raise ValueError("a square 6x6 quotient system is required")
    if np.max(np.abs(system.linear[:5, :4])) > 1e-12:
        raise ValueError("distance equations must not contain linear depth terms")
    angle_matrix = np.asarray(system.linear[:5, 4:6], dtype=np.float64)
    if np.linalg.matrix_rank(angle_matrix, tol=1e-10) != 2:
        raise ValueError("cos/sin coefficient matrix must have rank two")

    depth_polynomials = depth_polynomials_from_system(
        system, depth_scale=depth_scale
    )

    left_null = scipy.linalg.null_space(angle_matrix.T).T
    quadratics = [
        _linear_combination(depth_polynomials, row) for row in left_null
    ]
    angle_recovery = -np.linalg.pinv(angle_matrix)
    cosine = _linear_combination(
        depth_polynomials, angle_recovery[0], normalize=False
    )
    sine = _linear_combination(
        depth_polynomials, angle_recovery[1], normalize=False
    )
    circle = _multiply(cosine, cosine)
    for exponent, coefficient in _multiply(sine, sine).items():
        circle[exponent] = circle.get(exponent, 0.0) + coefficient
    circle[(0, 0, 0, 0)] = circle.get((0, 0, 0, 0), 0.0) - 1.0
    scale = max(abs(value) for value in circle.values())
    circle = {key: value / scale for key, value in circle.items()}
    return quadratics + [circle], angle_recovery, np.asarray(left_null)


def _eliminate_rank_one_angle(
    system: QuadraticPolynomialSystem, depth_scale: float
) -> tuple[list[Polynomial], np.ndarray, np.ndarray]:
    """秩一角度布局化为四个深度二次式；圆方程最后产生正负两支。"""
    angle_matrix = np.asarray(system.linear[:5, 4:6], dtype=np.float64)
    if np.linalg.matrix_rank(angle_matrix, tol=1e-10) != 1:
        raise ValueError("rank-one angle elimination requires rank one")
    depth_polynomials = depth_polynomials_from_system(
        system, depth_scale=depth_scale
    )
    left_null = scipy.linalg.null_space(angle_matrix.T).T
    quadratics = [
        _linear_combination(depth_polynomials, row) for row in left_null
    ]
    return quadratics, -np.linalg.pinv(angle_matrix), scipy.linalg.null_space(
        angle_matrix
    )[:, 0]


def _macaulay_matrix(
    polynomials: list[Polynomial], degrees: Iterable[int], macaulay_degree: int
) -> tuple[np.ndarray, list[Exponent]]:
    columns = _monomials(macaulay_degree)
    column_index = {exponent: index for index, exponent in enumerate(columns)}
    rows = []
    for polynomial, degree in zip(polynomials, degrees):
        for multiplier in _monomials(macaulay_degree - degree):
            row = np.zeros(len(columns), dtype=np.complex128)
            for exponent, coefficient in polynomial.items():
                row[column_index[_add_exponents(multiplier, exponent)]] = coefficient
            rows.append(row)
    return np.asarray(rows), columns


def _ordered_rref(
    matrix: np.ndarray, tolerance: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """按既定列顺序做带行选主元的 Gauss-Jordan 消元。"""
    work = np.asarray(matrix, dtype=np.complex128).copy()
    row_norms = np.linalg.norm(work, axis=1)
    work = work[row_norms > 0.0]
    work /= row_norms[row_norms > 0.0, None]
    # 先移除线性相关行，避免在 Gauss-Jordan 中传播近零行。
    _, triangular, row_permutation = scipy.linalg.qr(
        work.T, mode="economic", pivoting=True, check_finite=False
    )
    diagonal = np.abs(np.diag(triangular))
    rank = int(np.count_nonzero(diagonal > tolerance * diagonal[0]))
    work = work[np.asarray(row_permutation[:rank], dtype=int)]

    pivot_columns = []
    pivot_values = []
    pivot_row = 0
    for column in range(work.shape[1]):
        candidate = pivot_row + int(np.argmax(np.abs(work[pivot_row:, column])))
        value = abs(work[candidate, column])
        if value <= tolerance:
            continue
        if candidate != pivot_row:
            work[[pivot_row, candidate]] = work[[candidate, pivot_row]]
        pivot_values.append(abs(work[pivot_row, column]))
        work[pivot_row] /= work[pivot_row, column]
        factors = work[:, column].copy()
        factors[pivot_row] = 0.0
        work -= factors[:, None] * work[pivot_row]
        pivot_columns.append(column)
        pivot_row += 1
        if pivot_row == rank:
            break
    if pivot_row != rank:
        raise RuntimeError(f"ordered elimination found {pivot_row}/{rank} pivots")
    return work, np.asarray(pivot_columns, dtype=int), np.asarray(pivot_values)


def _solve_depth_action_matrix(
    polynomials: list[Polynomial],
    degrees: tuple[int, ...],
    macaulay_degree: int,
    quotient_dimension: int,
    rank_tolerance: float,
) -> tuple[np.ndarray, ActionMatrixDiagnostics]:
    macaulay, monomials = _macaulay_matrix(
        polynomials, degrees, macaulay_degree
    )
    reduced, pivot_indices, pivot_values = _ordered_rref(
        macaulay, rank_tolerance
    )
    rank = len(pivot_indices)
    pivot_set = set(pivot_indices)
    free_indices = np.asarray(
        [index for index in range(macaulay.shape[1]) if index not in pivot_set],
        dtype=int,
    )
    if len(free_indices) != quotient_dimension:
        raise RuntimeError(
            f"expected quotient dimension {quotient_dimension}, "
            f"got {len(free_indices)} (rank={rank})"
        )
    basis = [monomials[index] for index in free_indices]
    if max(map(sum, basis)) >= macaulay_degree:
        raise RuntimeError("dynamic quotient basis reaches the Macaulay boundary")

    representation = np.zeros(
        (len(monomials), quotient_dimension), dtype=np.complex128
    )
    representation[free_indices, np.arange(quotient_dimension)] = 1.0
    representation[pivot_indices] = -reduced[:, free_indices]
    monomial_index = {exponent: index for index, exponent in enumerate(monomials)}
    actions = []
    for variable in range(4):
        action = np.empty(
            (quotient_dimension, quotient_dimension), dtype=np.complex128
        )
        unit = tuple(1 if index == variable else 0 for index in range(4))
        for column, exponent in enumerate(basis):
            product = _add_exponents(exponent, unit)
            action[:, column] = representation[monomial_index[product]]
        actions.append(action)

    rng = np.random.default_rng(0x2CBE)
    weights = rng.normal(size=4)
    combined = sum(weight * action for weight, action in zip(weights, actions))
    _, eigenvectors = np.linalg.eig(combined.T)
    depths = np.empty((len(eigenvectors), 4), dtype=np.complex128)
    for root_index, vector in enumerate(eigenvectors.T):
        denominator = np.vdot(vector, vector)
        for variable, action in enumerate(actions):
            depths[root_index, variable] = (
                np.vdot(vector, action.T @ vector) / denominator
            )

    diagnostics = ActionMatrixDiagnostics(
        macaulay_degree=macaulay_degree,
        row_count=macaulay.shape[0],
        column_count=macaulay.shape[1],
        rank=rank,
        quotient_dimension=len(free_indices),
        basis_max_degree=max(map(sum, basis)),
        pivot_min_abs=float(np.min(pivot_values)),
        pivot_ratio=float(np.max(pivot_values) / np.min(pivot_values)),
        basis_signature=hashlib.sha1(
            repr(tuple(basis)).encode("utf-8")
        ).hexdigest()[:10],
    )
    return depths, diagnostics


def solve_action_matrix(
    system: QuadraticPolynomialSystem,
    *,
    rank_tolerance: float = 1e-10,
    depth_scale: float = 16.0,
    polish_iterations: int = 3,
) -> ActionMatrixResult:
    """返回方形商系统的全部32个复根。首版使用动态 QR 选择商环基。"""
    angle_matrix = np.asarray(system.linear[:5, 4:6], dtype=np.float64)
    angle_rank = int(np.linalg.matrix_rank(angle_matrix, tol=1e-10))
    if angle_rank == 2:
        polynomials, angle_recovery, _ = eliminate_angle_variables(
            system, depth_scale=depth_scale
        )
        scaled_depths, diagnostics = _solve_depth_action_matrix(
            polynomials, (2, 2, 2, 4), 7, 32, rank_tolerance
        )
        angle_null = None
    elif angle_rank == 1:
        polynomials, angle_recovery, angle_null = _eliminate_rank_one_angle(
            system, depth_scale
        )
        scaled_depths, diagnostics = _solve_depth_action_matrix(
            polynomials, (2, 2, 2, 2), 5, 16, rank_tolerance
        )
    else:
        raise ValueError("the selected subsystem does not constrain the layer angle")

    roots = []
    depth_polynomials = depth_polynomials_from_system(system)
    for scaled_depth in scaled_depths:
        depth = depth_scale * scaled_depth
        values = np.asarray([
            sum(coefficient * np.prod(depth ** exponent)
                for exponent, coefficient in polynomial.items())
            for polynomial in depth_polynomials
        ])
        particular = angle_recovery @ values
        if angle_null is None:
            angles = [particular]
        else:
            radius = np.sqrt(complex(1.0 - particular @ particular))
            angles = [particular + radius * angle_null,
                      particular - radius * angle_null]
        for angle in angles:
            root = np.concatenate([depth, angle])
            for _ in range(polish_iterations):
                delta = np.linalg.solve(
                    system.jacobian(root), -system.evaluate(root)
                )
                root += delta
            roots.append(root)
    roots_array = np.asarray(roots)
    residuals = np.asarray([
        float(np.max(np.abs(system.evaluate(root)))) for root in roots_array
    ])
    return ActionMatrixResult(roots_array, residuals, diagnostics)


def depth_polynomials_from_system(
    system: QuadraticPolynomialSystem, *, depth_scale: float = 1.0
) -> list[Polynomial]:
    """返回五条距离式中不含 cos/sin 的部分。"""
    polynomials = []
    for equation in range(5):
        polynomial: Polynomial = {(0, 0, 0, 0): system.constant[equation]}
        for i in range(4):
            for j in range(i, 4):
                coefficient = system.quadratic[equation, i, j]
                if i != j:
                    coefficient += system.quadratic[equation, j, i]
                if coefficient != 0.0:
                    exponent = [0, 0, 0, 0]
                    exponent[i] += 1
                    exponent[j] += 1
                    polynomial[tuple(exponent)] = coefficient * depth_scale ** 2
        polynomials.append(polynomial)
    return polynomials
