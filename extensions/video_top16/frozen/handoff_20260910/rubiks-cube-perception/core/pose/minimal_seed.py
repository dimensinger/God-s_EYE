"""Original pixels to fixed-template seeds for a proposed corner correspondence.

The correspondence and active axis are inputs. This module does not claim to
discover physical identities from unordered detector points. A seed must still
be scored with all observations and refined before it can update a tracker.
"""
from __future__ import annotations
from dataclasses import dataclass
import math
from time import perf_counter
import cv2
import numpy as np
from core.utils.cube_model import CENTERS_3D, CORNERS_3D_BASE
from .algebraic_adapter import CanonicalPolynomialSystem, axis_canonicalization, try_solve_canonical_full
from .hypotheses import PoseState
from .refinement import CameraModel


def image_bearings(pixels, camera: CameraModel):
    pixels = np.asarray(pixels, dtype=np.float64)
    if pixels.ndim != 2 or pixels.shape[1] != 2 or not np.isfinite(pixels).all():
        raise ValueError("pixels must be finite Nx2 original-image coordinates")
    homogeneous = np.column_stack((pixels, np.ones(len(pixels))))
    normalized = homogeneous @ np.linalg.inv(camera.intrinsic_matrix).T
    xy = normalized[:, :2]/normalized[:, 2:3]
    if camera.distortion_coefficients.size:
        xy = cv2.undistortPointsIter(xy.reshape(-1, 1, 2), np.eye(3), camera.distortion_coefficients,
                                    None, None, (cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, 50, 1e-12)).reshape(-1, 2)
    rays = np.column_stack((xy, np.ones(len(xy))))
    if not np.isfinite(rays).all():
        raise ValueError("pixel undistortion failed")
    return rays/np.linalg.norm(rays, axis=1, keepdims=True)


def build_minimal_system(pixels, corner_model_ids, camera: CameraModel, axis="z"):
    ids = tuple(corner_model_ids)
    if len(ids) != 4 or len(set(ids)) != 4 or any(isinstance(i, bool) or not isinstance(i, (int, np.integer)) or not 6 <= i < 14 for i in ids):
        raise ValueError("four distinct global corner IDs in [6,14) required")
    mapping = axis_canonicalization(axis)
    canonical_ids = np.array([mapping.corner_physical_to_canonical[i-6] for i in ids], dtype=int)
    if np.all(canonical_ids < 4) or np.all(canonical_ids >= 4):
        raise ValueError("quartet must include both end layers")
    rays = image_bearings(pixels, camera)
    if len(rays) != 4:
        raise ValueError("four image points required")
    points = CORNERS_3D_BASE[canonical_ids]
    offsets, coefficients = points.copy(), np.zeros((4, 3, 2))
    for index, (x, y, _) in enumerate(points):
        if canonical_ids[index] >= 4:
            offsets[index, :2] = 0
            coefficients[index, :2] = [[x, -y], [y, x]]
    quadratic, linear, constant = np.zeros((7, 6, 6)), np.zeros((7, 6)), np.zeros(7)
    equation = 0
    for i in range(4):
        for j in range(i+1, 4):
            quadratic[equation, i, i] = quadratic[equation, j, j] = 1
            quadratic[equation, i, j] = quadratic[equation, j, i] = -float(rays[i] @ rays[j])
            delta, coeff = offsets[i]-offsets[j], coefficients[i]-coefficients[j]
            # The squared planar rotation contributes a constant on c²+s²=1.
            constant[equation] = -float(delta @ delta)-float(np.trace(coeff.T @ coeff))/2
            linear[equation, 4:6] = -2*coeff.T @ delta
            equation += 1
    quadratic[6, 4, 4] = quadratic[6, 5, 5] = 1
    constant[6] = -1
    return CanonicalPolynomialSystem(quadratic, linear, constant), rays, canonical_ids


def _rz(angle):
    c, s = math.cos(angle), math.sin(angle)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]], dtype=np.float64)


def _project(points, rotation, translation, camera):
    camera_points = points @ rotation.T+translation
    normalized, _ = cv2.projectPoints(camera_points, np.zeros(3), np.zeros(3), np.eye(3), camera.distortion_coefficients)
    homogeneous = np.column_stack((normalized.reshape(-1, 2), np.ones(len(points)))) @ camera.intrinsic_matrix.T
    return homogeneous[:, :2]/homogeneous[:, 2:3], camera_points[:, 2]


@dataclass(frozen=True)
class MinimalSeed:
    root_index: int
    quotient_rotation_canonical: np.ndarray
    translation: np.ndarray
    phi_rad: float
    corner_reprojection_rms_px: float
    alignment_rms_model_units: float
    full_seven_equation_max_abs: float
    state: PoseState | None
    split_status: str
    center_circle_residual: float | None
    center_sigma_min: float | None
    center_condition_number: float | None


@dataclass(frozen=True)
class MinimalSeedReport:
    status: str
    seeds: tuple[MinimalSeed, ...]
    algebraic_outcome: object | None
    elapsed_ms: float
    reason: str | None = None


def _real_square_root(root, system, omitted_equation):
    """A large depth cannot hide a non-real angle component."""
    if np.max(np.abs(root.imag)/(1+np.abs(root.real))) > 1e-8:
        return None
    real = root.real
    keep = [index for index in range(7) if index != omitted_equation]
    # Only the selected square subsystem must vanish for noisy input. The
    # seventh equation is retained as a scoring diagnostic, never discarded.
    if np.max(np.abs(system.evaluate(real)[keep])) > 1e-7:
        return None
    return real


def solve_minimal_seeds(pixels, corner_model_ids, camera: CameraModel, *, axis="z",
                        center_pixels=None, center_model_ids=(), facelet_state_id="unknown",
                        budget=None, native=True):
    start = perf_counter()
    system, rays, canonical_ids = build_minimal_system(pixels, corner_model_ids, camera, axis)
    mapping = axis_canonicalization(axis)
    center_ids = tuple(center_model_ids)
    if len(set(center_ids)) != len(center_ids) or any(isinstance(i, bool) or not isinstance(i, (int, np.integer)) or not 0 <= i < 6 for i in center_ids):
        raise ValueError("center IDs must be distinct global IDs in [0,6)")
    center_rays = np.empty((0, 3)) if not center_ids else image_bearings(center_pixels, camera)
    if len(center_rays) != len(center_ids):
        raise ValueError("center point and ID counts differ")
    if budget is not None and not budget.reserve_full_call():
        return MinimalSeedReport("BUDGET_EXHAUSTED", (), None, (perf_counter()-start)*1000)
    outcome = try_solve_canonical_full(system, native=native)
    if not outcome.ok:
        return MinimalSeedReport("ALGEBRAIC_FAILURE", (), outcome, (perf_counter()-start)*1000, outcome.message)
    seeds = []
    image = np.asarray(pixels)
    for root_index, root in enumerate(outcome.candidates.roots):
        root = _real_square_root(root, system, outcome.candidates.omitted_equation)
        if root is None:
            continue
        if np.any(root[:4] <= 0):
            continue
        phi = math.atan2(root[5], root[4])
        if abs(phi) > math.pi/2+1e-8:
            continue
        objects = CORNERS_3D_BASE[canonical_ids].copy()
        lower = canonical_ids >= 4
        objects[lower] = objects[lower] @ _rz(phi).T
        camera_points = root[:4, None]*rays
        object_mean, camera_mean = objects.mean(axis=0), camera_points.mean(axis=0)
        u, _, vt = np.linalg.svd((objects-object_mean).T @ (camera_points-camera_mean))
        correction = np.diag([1, 1, np.linalg.det(vt.T @ u.T)])
        rotation = vt.T @ correction @ u.T
        translation = camera_mean-rotation @ object_mean
        predicted, depths = _project(objects, rotation, translation, camera)
        if np.any(depths <= 0):
            continue
        alignment = float(np.sqrt(np.mean(np.sum((objects @ rotation.T+translation-camera_points)**2, axis=1))))
        pixel_rms = float(np.sqrt(np.mean(np.sum((predicted-image)**2, axis=1))))
        matrices, rhs = [], []
        for identity, ray in zip(center_ids, center_rays):
            x, y, z = CENTERS_3D[mapping.center_physical_to_canonical[identity]]
            if np.hypot(x, y) < 1e-12:
                continue
            normalized_x, normalized_y = ray[:2]/ray[2]
            cross = np.array([[1, 0, -normalized_x], [0, 1, -normalized_y]])
            columns = rotation @ np.array([[x, -y], [y, x], [0, 0]])
            matrices.append(cross @ columns)
            rhs.append(-cross @ (rotation @ [0, 0, z]+translation))
        state, circle, sigma, condition = None, None, None, None
        split_status = "QUOTIENT_ONLY_NO_OFF_AXIS_CENTER"
        if matrices:
            matrix, target = np.vstack(matrices), np.concatenate(rhs)
            cs, _, rank, singular_values = np.linalg.lstsq(matrix, target, rcond=None)
            sigma = float(singular_values[-1])
            condition = float(singular_values[0]/max(sigma, np.finfo(float).tiny))
            circle = float(abs(cs @ cs-1))
            theta1 = math.atan2(cs[1], cs[0])
            theta2 = phi-theta1
            split_status = "CENTER_SPLIT_REJECTED"
            if rank == 2 and sigma > 1e-8 and max(abs(theta1), abs(theta2)) <= math.pi/4+1e-8:
                state = PoseState(rotation @ _rz(theta1) @ mapping.rotation.T, translation,
                                  np.array([theta1, theta2]), axis, facelet_state_id)
                split_status = "UNREFINED_CENTER_SPLIT_SEED"
        seeds.append(MinimalSeed(root_index, rotation, translation, phi, pixel_rms, alignment,
                                 float(np.max(np.abs(system.evaluate(root)))), state, split_status, circle, sigma, condition))
    seeds.sort(key=lambda seed: (seed.corner_reprojection_rms_px, seed.root_index))
    elapsed = (perf_counter()-start)*1000
    return MinimalSeedReport("SEEDS_REQUIRE_FULL_OBSERVATION_VALIDATION" if seeds else "NO_PHYSICAL_SEED",
                             tuple(seeds), outcome, elapsed)
