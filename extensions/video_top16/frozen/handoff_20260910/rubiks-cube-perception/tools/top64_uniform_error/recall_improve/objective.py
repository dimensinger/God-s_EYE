"""GTR-R1 section 3: the unified whitened 2-D robust pixel objective.

The plan's model, with ``b_i = 0`` in this first round::

    u_i = L_i^-1 (y_i - g_{a_i}(q)),      t_i = ||u_i||_2
    E(q, a) = sum_i rho_delta(t_i)
    rho_delta(t) = 0.5 t^2            for t <= delta
                 = delta (t - 0.5 delta)   otherwise

Two things this module is careful about, both named in section 3:

* **the block guardrail** -- the loss acts on each point's 2-D whitened norm, not
  on x and y separately.  :func:`block_residual` builds
  ``u_tilde = sqrt(2 rho(t)) * u / t`` so that ``0.5 * sum ||u_tilde||^2 == E``
  exactly, and a least-squares caller must then use a *linear* outer loss.  No
  second Huber is applied anywhere.
* **the dead zone** -- the frozen refiner saturates every residual below
  ``saturation_radius_px`` to exactly zero, which is the zero-gradient plateau E01
  removes.  It is reproduced here as an explicit, switchable option so the
  legacy behaviour stays available as a control, never as a silent default.
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import linear_sum_assignment

# Section 3.1: the first round inherits the baseline's Huber delta (2.0, the
# default in robust_d4_matching/robust_d4_refine, not overridden by the solver).
DEFAULT_HUBER_DELTA = 2.0
# Dummy/miss cost in the assignment, matching match_class's dummy_z.
DEFAULT_DUMMY_Z = 5.0
# E12: the alternative block loss is a fixed-dof 2-D Student-t.  The scale is the
# calibrated per-class whitening (never estimated per frame), so a frame cannot
# absorb its error into an unbounded scale.
DEFAULT_STUDENT_T_NU = 4.0
LOSSES = ("huber", "student_t")


def huber_rho(t, delta: float = DEFAULT_HUBER_DELTA):
    """Huber loss on a non-negative scalar (vectorised)."""
    t = np.asarray(t, dtype=np.float64)
    return np.where(t <= delta, 0.5 * t * t, delta * (t - 0.5 * delta))


def student_t_rho(t, nu: float = DEFAULT_STUDENT_T_NU):
    """Two-dimensional Student-t negative log-likelihood in the whitened norm.

    ``rho_nu(t) = (1 + nu/2) * log(1 + t^2 / nu)`` -- the 2-D form (one term per
    point, not per coordinate), so the block guardrail below still applies.  The
    plan is explicit that this scale matrix is not a covariance and that no
    per-frame scale may be estimated without a full likelihood term; ``nu`` is
    fixed and the scale stays the calibrated whitening.
    """
    t = np.asarray(t, dtype=np.float64)
    return (1.0 + 0.5 * nu) * np.log1p(t * t / nu)


def rho_for(loss: str, t, delta: float = DEFAULT_HUBER_DELTA,
            nu: float = DEFAULT_STUDENT_T_NU):
    if loss == "huber":
        return huber_rho(t, delta)
    if loss == "student_t":
        return student_t_rho(t, nu)
    raise ValueError(f"unknown loss: {loss}")


def standardized_norm(delta_xy, sigma_px: float) -> float:
    """``t = || L^-1 (y - g) ||`` for an isotropic per-observation scale."""
    return float(np.linalg.norm(np.asarray(delta_xy, dtype=np.float64).reshape(2)
                                / float(sigma_px)))


def _excess(z: float, sigma_px: float, saturation_radius_px: float,
            deadzone_z: float) -> float:
    saturation_z = max(float(saturation_radius_px) / float(sigma_px), float(deadzone_z))
    return max(z - saturation_z, 0.0)


def block_residual(delta_xy, sigma_px: float, delta: float = DEFAULT_HUBER_DELTA,
                   saturation_radius_px: float = 0.0, deadzone_z: float = 0.0,
                   loss: str = "huber", nu: float = DEFAULT_STUDENT_T_NU):
    """2-D vector ``u_tilde`` with ``0.5 * ||u_tilde||^2 == rho(excess)``.

    ``saturation_radius_px = 0`` is the unified objective (no dead zone); the
    frozen refiner passed 3.0, which zeroes every residual under 3 px.  ``loss``
    selects the block loss (``huber`` by default, ``student_t`` for E12) and the
    equivalence above holds for either, which is what lets a linear-loss
    least-squares caller use it.
    """
    vector = np.asarray(delta_xy, dtype=np.float64).reshape(2)
    z = float(np.linalg.norm(vector)) / float(sigma_px)
    if z == 0.0:
        return np.zeros(2, dtype=np.float64)
    excess = _excess(z, sigma_px, saturation_radius_px, deadzone_z)
    if excess == 0.0:
        return np.zeros(2, dtype=np.float64)
    rho = float(rho_for(loss, excess, delta, nu))
    return vector * (np.sqrt(2.0 * rho) / (z * float(sigma_px)))


def pair_cost(distance_px, sigma_px: float, delta: float = DEFAULT_HUBER_DELTA,
              saturation_radius_px: float = 0.0, deadzone_z: float = 0.0,
              loss: str = "huber", nu: float = DEFAULT_STUDENT_T_NU):
    """``rho`` for one observation/prediction pair (scalar or array)."""
    distance = np.asarray(distance_px, dtype=np.float64)
    z = distance / float(sigma_px)
    saturation_z = max(float(saturation_radius_px) / float(sigma_px), float(deadzone_z))
    return rho_for(loss, np.maximum(z - saturation_z, 0.0), delta, nu)


def cost_matrix(observed, predicted, sigma_px, delta: float = DEFAULT_HUBER_DELTA,
                saturation_radius_px: float = 0.0, deadzone_z: float = 0.0,
                loss: str = "huber", nu: float = DEFAULT_STUDENT_T_NU):
    """Per-pair ``rho`` matrix for one point class."""
    observed = np.asarray(observed, dtype=np.float64).reshape(-1, 2)
    predicted = np.asarray(predicted, dtype=np.float64).reshape(-1, 2)
    if not len(observed) or not len(predicted):
        return np.zeros((len(observed), len(predicted)), dtype=np.float64)
    sigma = np.broadcast_to(np.asarray(sigma_px, dtype=np.float64), (len(observed),))
    distances = np.linalg.norm(observed[:, None] - predicted[None, :], axis=2)
    z = distances / sigma[:, None]
    excess = np.maximum(z - np.maximum(float(saturation_radius_px) / sigma,
                                       float(deadzone_z))[:, None], 0.0)
    return rho_for(loss, excess, delta, nu)


def assign_min_sum(cost, delta: float = DEFAULT_HUBER_DELTA,
                   dummy_z: float = DEFAULT_DUMMY_Z, loss: str = "huber",
                   nu: float = DEFAULT_STUDENT_T_NU):
    """Minimum-sum one-to-one assignment with dummy miss columns.

    Section 3.2's constraints exactly: every observation is used once, no model
    point is used twice, and an observation may take a dummy instead.  Unlike the
    frozen ``match_class`` there is **no** ``correct_radius`` lexicographic term,
    so the assignment minimises ``E`` itself rather than "count of <=5 px matches
    first".
    """
    cost = np.asarray(cost, dtype=np.float64)
    n_obs, n_pred = cost.shape
    if n_obs == 0:
        return [], [], 0.0
    dummy = float(rho_for(loss, dummy_z, delta, nu))
    padded = np.concatenate([cost, np.full((n_obs, n_obs), dummy)], axis=1)
    rows, columns = linear_sum_assignment(padded)
    assignment: list[int | None] = [None] * n_obs
    total = 0.0
    for row, column in zip(rows, columns):
        if column < n_pred:
            assignment[int(row)] = int(column)
            total += float(cost[row, column])
        else:
            total += dummy
    return assignment, total, dummy


def class_energy(observed, predicted, sigma_px, delta: float = DEFAULT_HUBER_DELTA,
                 saturation_radius_px: float = 0.0, deadzone_z: float = 0.0,
                 dummy_z: float = DEFAULT_DUMMY_Z, loss: str = "huber",
                 nu: float = DEFAULT_STUDENT_T_NU):
    """``(assignment, energy)`` for one class under the unified objective."""
    cost = cost_matrix(observed, predicted, sigma_px, delta, saturation_radius_px,
                       deadzone_z, loss, nu)
    if cost.size == 0:
        # No observation or no prediction: unmatched observations each pay the
        # dummy cost, which is what an empty prediction set means.
        return [None] * len(np.asarray(observed).reshape(-1, 2)), \
            float(rho_for(loss, dummy_z, delta, nu)) * len(
                np.asarray(observed).reshape(-1, 2))
    return assign_min_sum(cost, delta, dummy_z, loss, nu)[:2]


def unified_energy(q_vertices, q_centers, observed_vertices, observed_centers,
                   vertex_sigma: float, center_sigma: float,
                   delta: float = DEFAULT_HUBER_DELTA,
                   saturation_radius_px: float = 0.0, deadzone_z: float = 0.0,
                   loss: str = "huber", nu: float = DEFAULT_STUDENT_T_NU):
    """``E(q, a*)`` for one pose, with the optimal assignment for that pose."""
    _, energy_v = class_energy(observed_vertices, q_vertices, vertex_sigma, delta,
                               saturation_radius_px, deadzone_z, DEFAULT_DUMMY_Z,
                               loss, nu)
    _, energy_c = class_energy(observed_centers, q_centers, center_sigma, delta,
                               saturation_radius_px, deadzone_z, DEFAULT_DUMMY_Z,
                               loss, nu)
    return float(energy_v + energy_c)


def block_residual_vector(q_vertices, q_centers, observed_vertices, observed_centers,
                          assignment_v, assignment_c, vertex_sigma: float,
                          center_sigma: float, delta: float = DEFAULT_HUBER_DELTA,
                          saturation_radius_px: float = 0.0, deadzone_z: float = 0.0,
                          dummy_z: float = DEFAULT_DUMMY_Z, loss: str = "huber",
                          nu: float = DEFAULT_STUDENT_T_NU):
    """Stacked ``u_tilde`` for a *fixed* assignment, ready for a linear-loss fit."""
    parts = []
    for observed, predicted, assignment, sigma in (
            (observed_vertices, q_vertices, assignment_v, vertex_sigma),
            (observed_centers, q_centers, assignment_c, center_sigma)):
        observed = np.asarray(observed, dtype=np.float64).reshape(-1, 2)
        predicted = np.asarray(predicted, dtype=np.float64).reshape(-1, 2)
        for index, observation in enumerate(observed):
            target = assignment[index]
            if target is None:
                parts.append(np.array([np.sqrt(2.0 * float(
                    rho_for(loss, dummy_z, delta, nu))), 0.0]))
            else:
                parts.append(block_residual(observation - predicted[target], sigma,
                                            delta, saturation_radius_px, deadzone_z,
                                            loss, nu))
    return np.concatenate(parts) if parts else np.zeros(0, dtype=np.float64)


def energy_from_residual(residual) -> float:
    """``E = 0.5 * sum ||u_tilde||^2`` -- the equivalence the tests pin down."""
    residual = np.asarray(residual, dtype=np.float64)
    return float(0.5 * np.dot(residual, residual))
