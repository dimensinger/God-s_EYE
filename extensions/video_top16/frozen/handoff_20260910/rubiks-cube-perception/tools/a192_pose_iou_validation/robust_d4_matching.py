"""Consistent anonymous assignment and robust cost for D4 pose candidates."""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np
from scipy.optimize import linear_sum_assignment


def huber_norm(z, delta=2.0):
    z = np.asarray(z, dtype=np.float64)
    return np.where(z <= delta, 0.5*z*z, delta*(z-0.5*delta))


@dataclass(frozen=True)
class ClassMatch:
    predicted_indices: tuple[int | None, ...]
    distances_px: tuple[float, ...]
    standardized: tuple[float, ...]
    cost: float
    matched_count: int
    correct_flags: tuple[bool, ...]
    correct_count: int


@dataclass(frozen=True)
class AnonymousMatch:
    vertices: ClassMatch
    centers: ClassMatch
    cost_per_observation: float


def match_class(observed, predicted, sigma_px, *, delta=2.0, dummy_z=5.0,
                deadzone_z=0.0, saturation_radius_px=0.0,
                correct_radius_px=float("inf"), visible=None):
    observed = np.asarray(observed, dtype=np.float64).reshape(-1, 2)
    predicted = np.asarray(predicted, dtype=np.float64).reshape(-1, 2)
    sigma = np.broadcast_to(np.asarray(sigma_px, dtype=np.float64), (len(observed),))
    if not len(observed):
        return ClassMatch((), (), (), 0.0, 0, (), 0)
    if np.any(~np.isfinite(sigma)) or np.any(sigma <= 0):
        raise ValueError("sigma_px must be positive and finite")
    distances = np.linalg.norm(observed[:, None]-predicted[None, :], axis=2)
    standardized = distances/sigma[:, None]
    saturation = np.maximum(float(saturation_radius_px), deadzone_z*sigma)
    excess = np.maximum(distances-saturation[:, None], 0.0)/sigma[:, None]
    real_cost = huber_norm(excess, delta)
    dummy_cost = float(huber_norm(dummy_z, delta))
    # Normalize, do not truncate, the secondary cost: Hungarian, reporting and
    # fixed-assignment refinement then use the same Huber objective. Each edge
    # contributes at most one normalized unit, so n+1 strictly prioritizes an
    # additional correct match. Unlimited radius preserves the legacy objective.
    secondary = np.concatenate((real_cost, np.full(
        (len(observed), len(observed)), dummy_cost)), axis=1)
    if not np.all(np.isfinite(secondary)):
        raise ValueError("nonfinite observation or matching cost")
    allocation = secondary.copy()
    if np.isfinite(correct_radius_px):
        primary = np.concatenate((distances > correct_radius_px,
                                  np.ones((len(observed), len(observed)), dtype=bool)), axis=1)
        allocation = primary*(len(observed)+1.0) + secondary/max(1., float(secondary.max()))
    if visible is not None:
        visible=np.asarray(visible,dtype=bool)
        if visible.shape!=(len(predicted),):raise ValueError('visibility mask shape')
        # There is one unmatched slot per observation. Hidden model points
        # must be strictly worse than every such slot, even at zero distance.
        allocation[:,np.flatnonzero(~visible)]=float(np.max(allocation))+len(observed)+1.
    rows, columns = linear_sum_assignment(allocation)
    assignments = []
    selected_distances = []
    selected_z = []
    correct = []
    for row, column in zip(rows, columns):
        if column < len(predicted):
            assignments.append(int(column))
            selected_distances.append(float(distances[row, column]))
            selected_z.append(float(standardized[row, column]))
            correct.append(bool(distances[row, column] <= correct_radius_px))
        else:
            assignments.append(None)
            selected_distances.append(float(dummy_z*sigma[row]))
            selected_z.append(float(dummy_z))
            correct.append(False)
    selected_cost = []
    for row, column in zip(rows, columns):
        selected_cost.append(float(real_cost[row, column]) if column < len(predicted)
                             else dummy_cost)
    return ClassMatch(tuple(assignments), tuple(selected_distances), tuple(selected_z),
                      float(sum(selected_cost)),
                      sum(item is not None for item in assignments), tuple(correct),
                      sum(correct))


def match_anonymous(vertices, centers, predicted_vertices, predicted_centers,
                    vertex_sigma_px, center_sigma_px, *, delta=2.0, dummy_z=5.0,
                    deadzone_z=0.0, saturation_radius_px=0.0,
                    correct_radius_px=float("inf"), vertex_visible=None, center_visible=None):
    vm = match_class(vertices, predicted_vertices, vertex_sigma_px,
                     delta=delta, dummy_z=dummy_z, deadzone_z=deadzone_z,
                     saturation_radius_px=saturation_radius_px,
                     correct_radius_px=correct_radius_px,visible=vertex_visible)
    cm = match_class(centers, predicted_centers, center_sigma_px,
                     delta=delta, dummy_z=dummy_z, deadzone_z=deadzone_z,
                     saturation_radius_px=saturation_radius_px,
                     correct_radius_px=correct_radius_px,visible=center_visible)
    count = len(vm.predicted_indices)+len(cm.predicted_indices)
    return AnonymousMatch(vm, cm, (vm.cost+cm.cost)/max(count, 1))


def robust_vector_residual(delta_xy, sigma_px, *, huber_delta=2.0,
                           deadzone_z=0.0, saturation_radius_px=0.0):
    """Vector whose half squared norm equals Huber(norm(delta/sigma))."""
    delta_xy = np.asarray(delta_xy, dtype=np.float64).reshape(2)
    zvec = delta_xy/float(sigma_px)
    z = float(np.linalg.norm(zvec))
    if z == 0.0:
        return zvec
    saturation_z = max(float(saturation_radius_px)/float(sigma_px), deadzone_z)
    excess = max(z-saturation_z, 0.0)
    if excess == 0.0:
        return np.zeros(2, dtype=np.float64)
    rho = float(huber_norm(excess, huber_delta))
    return zvec*(np.sqrt(2.0*rho)/z)
