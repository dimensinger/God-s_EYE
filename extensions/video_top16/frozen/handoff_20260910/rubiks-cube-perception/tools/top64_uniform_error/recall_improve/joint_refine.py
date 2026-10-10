"""GTR-R1 section 3.3: full-state refinement under the unified objective.

Mirrors the frozen ``refine_state`` outer loop (project -> assign -> bounded
least-squares on the fixed assignment -> repeat) but with the unified objective
and with the three knobs the E01-E04 arms change, each independently:

``residual_saturation_px``
    the dead zone inside the *residual*.  The frozen refiner passes 3.0, which
    zeroes every residual under 3 px and therefore gives the optimiser no gradient
    there; 0.0 is the unified target (E01).
``assignment_mode``
    ``"legacy"`` reproduces ``match_anonymous`` including its lexicographic
    "count of <=5 px matches first" term; ``"unified"`` uses
    :func:`objective.assign_min_sum`, which minimises E itself (E02).
``vertex_sigma`` / ``center_sigma``
    the per-class whitening scales (E04).

Deliberately *not* reproduced from the frozen refiner: its ``success`` flag, which
requires at least 4 ``<=5 px`` corners and 1 ``<=5 px`` centre *under the legacy
rule*.  Dropping a numerically valid child because of a support-count condition is
exactly what section 6 tells the arms not to do, so the scaffold keeps every
finite, geometrically legal child and reports the support counts instead of gating
on them.  That scaffold difference is registered separately as E00R.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import least_squares

from tools.a192_pose_iou_validation.robust_d4_matching import match_anonymous
from tools.a192_pose_iou_validation.robust_d4_refine import project_state

from . import objective as obj

# The frozen solver's refine call, read from solver.py rather than assumed.
FROZEN_REFINE_KWARGS = {"vertex_sigma": 3.0, "center_sigma": 3.0,
                        "saturation_radius_px": 3.0, "correct_radius_px": 5.0}
LEGACY_SATURATION_PX = 3.0

BOUNDS_LOWER = np.array([-4 * np.pi] * 3 + [-100.0, -100.0, 0.05] + [-np.pi / 4] * 2)
BOUNDS_UPPER = np.array([4 * np.pi] * 3 + [100.0, 100.0, 100.0] + [np.pi / 4] * 2)


@dataclass
class UnifiedRefineResult:
    q: np.ndarray
    energy: float
    assignment_vertices: tuple = ()
    assignment_centers: tuple = ()
    success: bool = False
    outer_iterations: int = 0
    function_evaluations: int = 0
    support_vertices: int = 0
    support_centers: int = 0
    energy_trace: list = field(default_factory=list)


def energy_of(q, vertices, centers, K, geometry, vertex_sigma, center_sigma,
              huber_delta=obj.DEFAULT_HUBER_DELTA, saturation_radius_px=0.0,
              loss="huber", student_t_nu=obj.DEFAULT_STUDENT_T_NU):
    """Unified ``E(q, a*)`` -- the quantity E03 ranks by."""
    pv, pc = project_state(q, K, geometry)
    return obj.unified_energy(pv, pc, vertices, centers, vertex_sigma, center_sigma,
                              huber_delta, saturation_radius_px, 0.0, loss,
                              student_t_nu)


def _legacy_match(q, vertices, centers, K, geometry, vertex_sigma, center_sigma,
                  huber_delta, dummy_z, correct_radius_px):
    pv, pc = project_state(q, K, geometry)
    return match_anonymous(vertices, centers, pv, pc, vertex_sigma, center_sigma,
                           delta=huber_delta, dummy_z=dummy_z,
                           saturation_radius_px=LEGACY_SATURATION_PX,
                           correct_radius_px=correct_radius_px)


def _unified_assignment(q, vertices, centers, K, geometry, vertex_sigma, center_sigma,
                        huber_delta, dummy_z, saturation_radius_px,
                        loss="huber", student_t_nu=obj.DEFAULT_STUDENT_T_NU):
    pv, pc = project_state(q, K, geometry)
    a_v, _ = obj.class_energy(vertices, pv, vertex_sigma, huber_delta,
                              saturation_radius_px, 0.0, dummy_z, loss, student_t_nu)
    a_c, _ = obj.class_energy(centers, pc, center_sigma, huber_delta,
                              saturation_radius_px, 0.0, dummy_z, loss, student_t_nu)
    support_v = sum(1 for i, a in enumerate(a_v)
                    if a is not None and np.linalg.norm(vertices[i] - pv[a]) <= 5.0)
    support_c = sum(1 for i, a in enumerate(a_c)
                    if a is not None and np.linalg.norm(centers[i] - pc[a]) <= 5.0)
    return tuple(a_v), tuple(a_c), support_v, support_c


def refine_unified(q0, vertices, centers, K, geometry, *,
                   vertex_sigma: float = 3.0, center_sigma: float = 3.0,
                   huber_delta: float = obj.DEFAULT_HUBER_DELTA,
                   residual_saturation_px: float = 0.0,
                   assignment_mode: str = "unified",
                   correct_radius_px: float = 5.0,
                   dummy_z: float = obj.DEFAULT_DUMMY_Z,
                   max_outer: int = 3, max_nfev: int = 20,
                   robust_loss: str = "huber",
                   student_t_nu: float = obj.DEFAULT_STUDENT_T_NU) -> UnifiedRefineResult:
    if assignment_mode not in ("legacy", "unified"):
        raise ValueError(assignment_mode)
    if robust_loss not in obj.LOSSES:
        raise ValueError(robust_loss)
    vertices = np.asarray(vertices, dtype=np.float64).reshape(-1, 2)
    centers = np.asarray(centers, dtype=np.float64).reshape(-1, 2)
    q = np.minimum(np.maximum(np.asarray(q0, dtype=np.float64).copy(),
                              BOUNDS_LOWER + 1e-10), BOUNDS_UPPER - 1e-10)
    total_nfev = 0
    previous = None
    assignment = ((), ())
    support = (0, 0)
    trace = []
    outer = 0
    for outer in range(1, max_outer + 1):
        if assignment_mode == "legacy":
            match = _legacy_match(q, vertices, centers, K, geometry, vertex_sigma,
                                  center_sigma, huber_delta, dummy_z, correct_radius_px)
            assignment = (tuple(match.vertices.predicted_indices),
                          tuple(match.centers.predicted_indices))
            support = (match.vertices.correct_count, match.centers.correct_count)
            # Same stop condition as the frozen refiner: matched_count, not
            # correct_count.
            if match.vertices.matched_count < 4 or match.centers.matched_count < 1:
                break
        else:
            a_v, a_c, sv, sc = _unified_assignment(
                q, vertices, centers, K, geometry, vertex_sigma, center_sigma,
                huber_delta, dummy_z, residual_saturation_px, robust_loss,
                student_t_nu)
            assignment = (a_v, a_c)
            support = (sv, sc)
        trace.append(energy_of(q, vertices, centers, K, geometry, vertex_sigma,
                               center_sigma, huber_delta, residual_saturation_px,
                               robust_loss, student_t_nu))

        def residual(x):
            pv, pc = project_state(x, K, geometry)
            return obj.block_residual_vector(
                pv, pc, vertices, centers, assignment[0], assignment[1],
                vertex_sigma, center_sigma, huber_delta, residual_saturation_px,
                0.0, dummy_z, robust_loss, student_t_nu)

        before = q.copy()
        result = least_squares(residual, q, bounds=(BOUNDS_LOWER, BOUNDS_UPPER),
                               method="trf", x_scale="jac", max_nfev=max_nfev,
                               ftol=1e-10, xtol=1e-10, gtol=1e-10)
        total_nfev += int(result.nfev)
        if np.all(np.isfinite(result.x)):
            q = result.x
        if assignment == previous and np.linalg.norm(q - before) < 1e-8:
            break
        previous = assignment

    energy = energy_of(q, vertices, centers, K, geometry, vertex_sigma, center_sigma,
                       huber_delta, residual_saturation_px, robust_loss,
                       student_t_nu)
    trace.append(energy)
    finite = bool(np.all(np.isfinite(q)))
    return UnifiedRefineResult(
        q=q, energy=float(energy),
        assignment_vertices=tuple(assignment[0]), assignment_centers=tuple(assignment[1]),
        # Physical success only: finite pose in front of the camera.  Support
        # counts are reported, never used as a keep/drop condition (section 6).
        success=bool(finite and q[5] > 0),
        outer_iterations=outer, function_evaluations=total_nfev,
        support_vertices=int(support[0]), support_centers=int(support[1]),
        energy_trace=[float(x) for x in trace])


def energy_never_increased(result: UnifiedRefineResult, tolerance: float = 1e-9) -> bool:
    """Section 6 acceptance rule: an update that raises E must have been rejected."""
    trace = result.energy_trace
    return all(b <= a + max(tolerance, 1e-9 * abs(a)) for a, b in zip(trace, trace[1:]))
