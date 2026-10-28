"""Bounded alternating anonymous assignment and pose refinement."""
from __future__ import annotations

from dataclasses import dataclass
import cv2
import numpy as np
from scipy.optimize import least_squares

from .robust_d4_matching import match_anonymous, robust_vector_residual
from .periodic_angles import canonicalize_q_angles
from .candidate_visibility import visibility_masks, ACTIVE_IMAGE


def match_state(q, vertices, centers, K, geometry, vertex_sigma=3., center_sigma=3., **kwargs):
    pv,pc=project_state(q,K,geometry)
    vv,cv=visibility_masks(q,K,geometry)
    return match_anonymous(vertices,centers,pv,pc,vertex_sigma,center_sigma,
                           vertex_visible=vv,center_visible=cv,**kwargs)


@dataclass(frozen=True)
class RefineResult:
    q: np.ndarray
    match: object
    success: bool
    outer_iterations: int
    function_evaluations: int
    jacobian_rank: int
    singular_values: tuple[float, ...]


def project_state(q, K, geometry):
    q = np.asarray(q, dtype=np.float64)
    corners = geometry.get_dynamic_corners("z", np.degrees(q[6]), np.degrees(q[7]))
    corner_xy, _ = cv2.projectPoints(corners, q[:3], q[3:6], K, None)
    center_xy, _ = cv2.projectPoints(geometry.CENTERS_3D, q[:3], q[3:6], K, None)
    return corner_xy.reshape(-1, 2), center_xy.reshape(-1, 2)


def _fixed_residual(q, vertices, centers, K, geometry, match,
                    vertex_sigma, center_sigma, huber_delta, deadzone_z,
                    saturation_radius_px):
    predicted_vertices, predicted_centers = project_state(q, K, geometry)
    vv,cv=visibility_masks(q,K,geometry)
    residuals = []
    for observed, index, sigma in zip(vertices, match.vertices.predicted_indices,
                                      np.broadcast_to(vertex_sigma, (len(vertices),))):
        if index is not None:
            if not vv[index]:
                residuals.extend((4.,0.));continue
            residuals.extend(robust_vector_residual(
                predicted_vertices[index]-observed, sigma,
                huber_delta=huber_delta, deadzone_z=deadzone_z,
                saturation_radius_px=saturation_radius_px))
    for observed, index, sigma in zip(centers, match.centers.predicted_indices,
                                      np.broadcast_to(center_sigma, (len(centers),))):
        if index is not None:
            if not cv[index]:
                residuals.extend((4.,0.));continue
            residuals.extend(robust_vector_residual(
                predicted_centers[index]-observed, sigma,
                huber_delta=huber_delta, deadzone_z=deadzone_z,
                saturation_radius_px=saturation_radius_px))
    return np.asarray(residuals, dtype=np.float64)


def _raw_matched_residual(q, vertices, centers, K, geometry, match,
                          vertex_sigma, center_sigma):
    predicted_vertices, predicted_centers = project_state(q, K, geometry)
    residuals = []
    for observed, index, sigma in zip(vertices, match.vertices.predicted_indices,
                                      np.broadcast_to(vertex_sigma, (len(vertices),))):
        if index is not None:
            residuals.extend((predicted_vertices[index]-observed)/sigma)
    for observed, index, sigma in zip(centers, match.centers.predicted_indices,
                                      np.broadcast_to(center_sigma, (len(centers),))):
        if index is not None:
            residuals.extend((predicted_centers[index]-observed)/sigma)
    return np.asarray(residuals, dtype=np.float64)


def _scaled_matching_jacobian(q, vertices, centers, K, geometry, match,
                              vertex_sigma, center_sigma):
    scales = np.array([np.radians(1.0)]*3+[0.03]*3+[np.radians(1.0)]*2)
    relative_step = 1e-4
    columns = []
    for index, scale in enumerate(scales):
        delta = np.zeros(8)
        delta[index] = relative_step*scale
        plus = _raw_matched_residual(q+delta, vertices, centers, K, geometry,
                                     match, vertex_sigma, center_sigma)
        minus = _raw_matched_residual(q-delta, vertices, centers, K, geometry,
                                      match, vertex_sigma, center_sigma)
        columns.append((plus-minus)/(2*relative_step))
    return np.column_stack(columns)


def refine_state(q0, vertices, centers, K, geometry, *, vertex_sigma=3.0,
                 center_sigma=3.0, huber_delta=2.0, dummy_z=5.0,
                 deadzone_z=0.0, saturation_radius_px=0.0,
                 correct_radius_px=float("inf"), max_outer=5, max_nfev=50,
                 periodic_angles=False):
    vertices = np.asarray(vertices, dtype=np.float64).reshape(-1, 2)
    centers = np.asarray(centers, dtype=np.float64).reshape(-1, 2)
    q = np.asarray(q0, dtype=np.float64).copy()
    lower = np.array([-4*np.pi]*3+[-100., -100., .05]+[-np.pi/4]*2)
    upper = np.array([4*np.pi]*3+[100., 100., 100.]+[np.pi/4]*2)
    if periodic_angles:
        # Keep angles continuous throughout all fixed-assignment steps.
        # Canonical representation is restored only before final re-matching.
        lower[6:]=-np.inf
        upper[6:]=np.inf
    q = np.minimum(np.maximum(q, lower+1e-10), upper-1e-10)
    total_nfev = 0
    previous_assignment = None
    last_result = None
    for outer in range(1, max_outer+1):
        pv, pc = project_state(q, K, geometry)
        match = match_state(q,vertices, centers, K, geometry, vertex_sigma, center_sigma,
                                delta=huber_delta, dummy_z=dummy_z,
                                deadzone_z=deadzone_z,
                                saturation_radius_px=saturation_radius_px,
                                correct_radius_px=correct_radius_px)
        assignment = (match.vertices.predicted_indices, match.centers.predicted_indices)
        if match.vertices.matched_count < 4 or match.centers.matched_count < 1:
            break
        before = q.copy()
        result = least_squares(
            _fixed_residual, q, bounds=(lower, upper), method="trf",
            args=(vertices, centers, K, geometry, match,
                  vertex_sigma, center_sigma, huber_delta, deadzone_z,
                  saturation_radius_px),
            max_nfev=max_nfev, x_scale="jac", ftol=1e-10, xtol=1e-10, gtol=1e-10)
        total_nfev += int(result.nfev)
        if np.all(np.isfinite(result.x)):
            q = result.x
            last_result = result
        if assignment == previous_assignment and np.linalg.norm(q-before) < 1e-8:
            break
        previous_assignment = assignment
    if periodic_angles:
        q=canonicalize_q_angles(q)
    pv, pc = project_state(q, K, geometry)
    final_match = match_state(q,vertices, centers, K, geometry, vertex_sigma, center_sigma,
                                  delta=huber_delta, dummy_z=dummy_z,
                                  deadzone_z=deadzone_z,
                                  saturation_radius_px=saturation_radius_px,
                                  correct_radius_px=correct_radius_px)
    jacobian = _scaled_matching_jacobian(q, vertices, centers, K, geometry,
                                         final_match, vertex_sigma, center_sigma)
    singular = np.linalg.svd(jacobian, compute_uv=False) if jacobian.size else np.empty(0)
    threshold = singular[0]*1e-8 if len(singular) else 0.0
    rank = int(np.sum(singular > threshold))
    success = bool(np.all(np.isfinite(q)) and q[5] > 0 and
                   final_match.vertices.correct_count >= 4 and
                   final_match.centers.correct_count >= 1)
    return RefineResult(q, final_match, success, outer if 'outer' in locals() else 0,
                        total_nfev, rank, tuple(float(x) for x in singular))
