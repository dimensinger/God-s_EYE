"""Trusted original-image edge samples for the joint pose objective.

The perception layer decides which model edges are safe to sample and performs
the image search.  This module contains no image, mask, GT, or grazing-set
selection logic.  It only describes a material point on the cube and one
calibrated (or explicitly uncalibrated) normal-direction pixel observation.
"""
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import math
from numbers import Integral

import numpy as np

from .hypotheses import PoseState


MAX_EDGE_COUNT = 16
MAX_SAMPLES_PER_EDGE = 3
MAX_EDGE_OBSERVATIONS = MAX_EDGE_COUNT * MAX_SAMPLES_PER_EDGE


class LayerRole(str, Enum):
    """How a material point moves under the active two-layer model."""

    STATIC = "STATIC"
    POSITIVE = "POSITIVE"
    NEGATIVE = "NEGATIVE"


def _finite_vector(value, shape, name: str) -> np.ndarray:
    result = np.asarray(value, dtype=np.float64).copy()
    if result.shape != shape or not np.all(np.isfinite(result)):
        raise ValueError(f"{name} must be finite with shape {shape}")
    result.setflags(write=False)
    return result


@dataclass(frozen=True)
class BodyPoint:
    """A cube material point in the zero-layer-angle model frame."""

    base_xyz_model: np.ndarray
    layer_role: LayerRole

    def __post_init__(self):
        object.__setattr__(self, "base_xyz_model", _finite_vector(
            self.base_xyz_model, (3,), "base_xyz_model"
        ))
        object.__setattr__(self, "layer_role", LayerRole(self.layer_role))


@dataclass(frozen=True)
class EdgeObservation:
    """One trusted 1D normal residual in original-image pixel coordinates.

    ``edge_id`` groups the three usual samples from one model edge for audit.
    It does not weaken the one-dimensional constraint or silently alter its
    variance.  Correlation-aware weighting can be added after real calibration.
    """

    observation_id: int
    edge_id: int
    sample_index: int
    body_point: BodyPoint
    observed_full_px: np.ndarray
    normal_full_px: np.ndarray
    variance_normal_px2: float
    detector_confidence: float
    source: str
    timestamp_s: float
    variance_calibrated: bool = False

    def __post_init__(self):
        for name in ("observation_id", "edge_id", "sample_index"):
            raw = getattr(self, name)
            if isinstance(raw, bool) or not isinstance(raw, Integral):
                raise TypeError(f"{name} must be an integer")
            value = int(raw)
            if value < 0:
                raise ValueError(f"{name} must be nonnegative")
            object.__setattr__(self, name, value)
        if self.sample_index >= MAX_SAMPLES_PER_EDGE:
            raise ValueError(
                f"sample_index must be in [0, {MAX_SAMPLES_PER_EDGE})"
            )
        if not isinstance(self.body_point, BodyPoint):
            raise TypeError("body_point must be a BodyPoint")
        observed = _finite_vector(self.observed_full_px, (2,), "observed_full_px")
        normal = np.asarray(self.normal_full_px, dtype=np.float64).copy()
        if normal.shape != (2,) or not np.all(np.isfinite(normal)):
            raise ValueError("normal_full_px must be a finite two-vector")
        norm = float(np.linalg.norm(normal))
        if norm <= 1e-12:
            raise ValueError("normal_full_px must have nonzero length")
        normal /= norm
        normal.setflags(write=False)
        variance = float(self.variance_normal_px2)
        if not math.isfinite(variance) or variance <= 0.0:
            raise ValueError("variance_normal_px2 must be positive and finite")
        confidence = float(self.detector_confidence)
        if not math.isfinite(confidence) or not 0.0 <= confidence <= 1.0:
            raise ValueError("detector_confidence must be finite and in [0, 1]")
        timestamp = float(self.timestamp_s)
        if not math.isfinite(timestamp):
            raise ValueError("timestamp_s must be finite")
        if not isinstance(self.source, str) or not self.source:
            raise ValueError("source must be a nonempty string")
        object.__setattr__(self, "observed_full_px", observed)
        object.__setattr__(self, "normal_full_px", normal)
        object.__setattr__(self, "variance_normal_px2", variance)
        object.__setattr__(self, "detector_confidence", confidence)
        object.__setattr__(self, "timestamp_s", timestamp)
        object.__setattr__(self, "variance_calibrated", bool(self.variance_calibrated))


@dataclass(frozen=True)
class EdgeProjectionLinearization:
    observation_id: int
    object_point: np.ndarray
    camera_point: np.ndarray
    predicted_full_px: np.ndarray
    residual_normal_px: float
    residual_jacobian: np.ndarray


def _axis_vector(axis: str) -> np.ndarray:
    result = np.zeros(3, dtype=np.float64)
    result[{"x": 0, "y": 1, "z": 2}[axis]] = 1.0
    return result


def _rotation_about_axis(axis: np.ndarray, angle: float) -> np.ndarray:
    cosine = math.cos(angle)
    sine = math.sin(angle)
    cross = np.array([
        [0.0, -axis[2], axis[1]],
        [axis[2], 0.0, -axis[0]],
        [-axis[1], axis[0], 0.0],
    ])
    return (cosine * np.eye(3) + sine * cross
            + (1.0 - cosine) * np.outer(axis, axis))


def body_points_and_angle_derivatives(
        state: PoseState, body_points,
        ) -> tuple[np.ndarray, np.ndarray]:
    """Vectorized material points and N x 3 x 2 angle derivatives."""
    body_points = tuple(body_points)
    if any(not isinstance(body_point, BodyPoint) for body_point in body_points):
        raise TypeError("every body point must be a BodyPoint")
    if not body_points:
        return np.empty((0, 3), dtype=np.float64), np.empty((0, 3, 2), dtype=np.float64)
    base = np.stack([body_point.base_xyz_model for body_point in body_points])
    roles = tuple(body_point.layer_role for body_point in body_points)
    axis = _axis_vector(state.axis)
    points = base.copy()
    derivatives = np.zeros((len(body_points), 3, 2), dtype=np.float64)
    positive = np.fromiter(
        (role is LayerRole.POSITIVE for role in roles), dtype=bool, count=len(roles)
    )
    negative = np.fromiter(
        (role is LayerRole.NEGATIVE for role in roles), dtype=bool, count=len(roles)
    )
    if np.any(positive):
        rotation = _rotation_about_axis(axis, -float(state.theta_rad[0]))
        points[positive] = base[positive] @ rotation.T
        derivatives[positive, :, 0] = -np.cross(axis, points[positive])
    if np.any(negative):
        rotation = _rotation_about_axis(axis, float(state.theta_rad[1]))
        points[negative] = base[negative] @ rotation.T
        derivatives[negative, :, 1] = np.cross(axis, points[negative])
    return points, derivatives


def body_point_and_angle_derivatives(
        state: PoseState, body_point: BodyPoint,
        ) -> tuple[np.ndarray, np.ndarray]:
    """Return dynamic model point and derivatives for theta1/theta2 radians."""
    points, derivatives = body_points_and_angle_derivatives(state, (body_point,))
    return points[0], derivatives[0]


def validate_edge_observations(
        observations,
        *,
        maximum: int = MAX_EDGE_OBSERVATIONS,
        ) -> tuple[EdgeObservation, ...]:
    """Freeze and validate a bounded trusted-edge observation list."""
    result = tuple(observations)
    if isinstance(maximum, bool) or not isinstance(maximum, Integral) or maximum < 0:
        raise ValueError("maximum must be a nonnegative integer")
    if len(result) > int(maximum):
        raise ValueError(f"at most {maximum} edge observations are allowed")
    if any(not isinstance(observation, EdgeObservation) for observation in result):
        raise TypeError("every edge observation must be an EdgeObservation")
    ids = [observation.observation_id for observation in result]
    if len(ids) != len(set(ids)):
        raise ValueError("edge observation IDs must be unique")
    grouped: dict[int, set[int]] = {}
    for observation in result:
        samples = grouped.setdefault(observation.edge_id, set())
        if observation.sample_index in samples:
            raise ValueError("sample_index must be unique within each edge_id")
        samples.add(observation.sample_index)
    if len(grouped) > MAX_EDGE_COUNT:
        raise ValueError(f"at most {MAX_EDGE_COUNT} distinct model edges are allowed")
    if any(len(samples) > MAX_SAMPLES_PER_EDGE for samples in grouped.values()):
        raise ValueError(
            f"at most {MAX_SAMPLES_PER_EDGE} samples per model edge are allowed"
        )
    return result
