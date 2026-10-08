"""Analytic derivatives of the v0.4.1 projected points and frozen-match residual.

The eight state coordinates are additive Rodrigues vector (radians), camera
translation (model units), and two z-layer angles (radians).  The caller still
owns visibility, surface-depth and distance-domain checks; their switches are
not differentiable.  This module never changes assignments or the objective.
"""
from __future__ import annotations

import cv2
import numpy as np

from core.utils.cube_model import CENTERS_3D, CORNERS_3D_BASE


def _skew(v: np.ndarray) -> np.ndarray:
    x, y, z = v
    return np.array([[0., -z, y], [z, 0., -x], [-y, x, 0.]])


def _right_jacobian(r: np.ndarray) -> np.ndarray:
    """SO(3) right Jacobian for the *additive* Rodrigues coordinates."""
    theta2 = float(r @ r)
    if theta2 < 1e-8:
        a = .5 - theta2 / 24. + theta2 * theta2 / 720.
        b = 1. / 6. - theta2 / 120. + theta2 * theta2 / 5040.
    else:
        theta = np.sqrt(theta2)
        a = (1. - np.cos(theta)) / theta2
        b = (theta - np.sin(theta)) / (theta2 * theta)
    s = _skew(r)
    return np.eye(3) - a * s + b * (s @ s)


def _model_points_with_angle_jacobian(q: np.ndarray):
    points = np.vstack((CORNERS_3D_BASE, CENTERS_3D)).astype(float, copy=True)
    derivatives = np.zeros((14, 3, 2), dtype=float)
    for layer, indices, direction in ((0, slice(0, 4), -1.), (1, slice(4, 8), 1.)):
        # The +Z layer's positive puzzle angle is a negative geometric turn.
        angle = direction * q[6 + layer]
        c, s = np.cos(angle), np.sin(angle)
        base = points[indices, :2].copy()
        points[indices, 0] = c * base[:, 0] - s * base[:, 1]
        points[indices, 1] = s * base[:, 0] + c * base[:, 1]
        derivatives[indices, 0, layer] = -direction * points[indices, 1]
        derivatives[indices, 1, layer] = direction * points[indices, 0]
    return points, derivatives


def project_with_jacobian(q: np.ndarray, K: np.ndarray):
    """Return (14,2) pixel coordinates and their (14,2,8) state derivative."""
    q = np.asarray(q, dtype=float)
    K = np.asarray(K, dtype=float)
    if q.shape != (8,) or K.shape != (3, 3):
        raise ValueError("Expected an eight-parameter state and 3x3 K")
    points, dpoints = _model_points_with_angle_jacobian(q)
    rotation = cv2.Rodrigues(q[:3])[0]
    camera = points @ rotation.T + q[3:6]
    homogeneous = camera @ K.T
    h2 = homogeneous[:, 2]
    if np.any(np.abs(h2) < 1e-12):
        raise ValueError("Point projects to infinity")
    uv = homogeneous[:, :2] / h2[:, None]

    dcamera = np.zeros((14, 3, 8), dtype=float)
    jr = _right_jacobian(q[:3])
    for i, p in enumerate(points):
        dcamera[i, :, :3] = -rotation @ _skew(p) @ jr
    dcamera[:, :, 3:6] = np.eye(3)
    dcamera[:, :, 6:8] = np.einsum("ij,njk->nik", rotation, dpoints)

    pixel_camera = np.empty((14, 2, 3), dtype=float)
    pixel_camera[:, 0, :] = (K[0] - uv[:, 0, None] * K[2]) / h2[:, None]
    pixel_camera[:, 1, :] = (K[1] - uv[:, 1, None] * K[2]) / h2[:, None]
    return uv, np.einsum("nij,njk->nik", pixel_camera, dcamera)


def radial_huber_with_jacobian(displacement: np.ndarray, weight: np.ndarray,
                               scale_px: float):
    """Exact two-component radial Huber residual and derivative per match."""
    z = np.asarray(displacement, dtype=float) / float(scale_px)
    weight = np.asarray(weight, dtype=float)
    radius = np.linalg.norm(z, axis=1)
    factor = np.ones_like(radius)
    large = radius > 1.
    factor[large] = np.sqrt(2. * radius[large] - 1.) / radius[large]
    sqrt_weight = np.sqrt(weight)
    residual = z * (factor * sqrt_weight)[:, None]
    derivative = (factor * sqrt_weight)[:, None, None] * np.broadcast_to(np.eye(2), (len(z), 2, 2)).copy()
    if np.any(large):
        rr = radius[large]
        f = factor[large]
        # df/dr / r, including the vector norm's own chain rule.
        radial = f * (1. / (2. * rr - 1.) - 1. / rr) / rr
        derivative[large] += (sqrt_weight[large] * radial)[:, None, None] * (
            z[large, :, None] * z[large, None, :])
    return residual, derivative / float(scale_px)


def frozen_residual_and_jacobian(q: np.ndarray, K: np.ndarray,
                                 observed_xy: np.ndarray, weight: np.ndarray,
                                 slots: np.ndarray, delta: np.ndarray,
                                 unmatched: np.ndarray, scale_px: float,
                                 visible_mask: np.ndarray | None = None):
    """Residual and Jacobian wrt normalized optimizer step.

    `slots` are frozen Hungarian assignments.  `visible_mask` is the current
    trial state's original visibility result, not an inferred smooth mask.
    For the coarse six-parameter stage, pass a six-element `delta`.
    """
    q = np.asarray(q, dtype=float)
    observed_xy = np.asarray(observed_xy, dtype=float)
    weight = np.asarray(weight, dtype=float)
    slots = np.asarray(slots, dtype=int)
    delta = np.asarray(delta, dtype=float)
    unmatched = np.asarray(unmatched, dtype=float)
    if delta.shape not in ((6,), (8,)) or observed_xy.shape != unmatched.shape or observed_xy.shape != (len(slots), 2):
        raise ValueError("Inconsistent frozen residual shapes")
    out = unmatched.copy()
    jac = np.zeros((len(slots), 2, len(delta)), dtype=float)
    ids = np.flatnonzero(slots >= 0)
    if visible_mask is not None:
        ids = ids[np.asarray(visible_mask, dtype=bool)[slots[ids]]]
    if len(ids):
        uv, d_uv = project_with_jacobian(q, K)
        residual, d_huber = radial_huber_with_jacobian(uv[slots[ids]] - observed_xy[ids],
                                                       weight[ids], scale_px)
        out[ids] = residual
        jac[ids] = np.einsum("nij,njk->nik", d_huber, d_uv[slots[ids], :, :len(delta)]) * delta
    return out.ravel(), jac.reshape(-1, len(delta))
