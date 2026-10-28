"""鲁棒位姿的状态、假设和帧级输出合同。"""
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import math

import numpy as np


def _finite_array(value, shape, name):
    result = np.asarray(value, dtype=np.float64).copy()
    if result.shape != shape or not np.all(np.isfinite(result)):
        raise ValueError(f"{name} must be finite with shape {shape}")
    result.setflags(write=False)
    return result


@dataclass(frozen=True)
class PoseState:
    rotation: np.ndarray
    translation: np.ndarray
    theta_rad: np.ndarray
    axis: str
    facelet_state_id: str = "unknown"

    def __post_init__(self):
        rotation = _finite_array(self.rotation, (3, 3), "rotation")
        if (not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-8, rtol=0.0)
                or not math.isclose(float(np.linalg.det(rotation)), 1.0, abs_tol=1e-8)):
            raise ValueError("rotation must be a proper orthonormal matrix")
        translation = np.asarray(self.translation, dtype=np.float64).reshape(-1).copy()
        if translation.shape != (3,) or not np.all(np.isfinite(translation)):
            raise ValueError("translation must be a finite three-vector")
        theta = np.asarray(self.theta_rad, dtype=np.float64).reshape(-1).copy()
        if theta.shape != (2,) or not np.all(np.isfinite(theta)):
            raise ValueError("theta_rad must be a finite two-vector")
        if self.axis not in ("x", "y", "z"):
            raise ValueError("axis must be 'x', 'y', or 'z'")
        if not isinstance(self.facelet_state_id, str) or not self.facelet_state_id:
            raise ValueError("facelet_state_id must be a nonempty string")
        translation.setflags(write=False)
        theta.setflags(write=False)
        object.__setattr__(self, "rotation", rotation)
        object.__setattr__(self, "translation", translation)
        object.__setattr__(self, "theta_rad", theta)


@dataclass(frozen=True)
class PoseHypothesis:
    state: PoseState
    assignment: tuple[tuple[int, int], ...]
    score: float
    covariance: np.ndarray | None = None
    observable_mask: np.ndarray | None = None
    evidence_rank: int = 0
    inlier_candidate_ids: tuple[int, ...] = ()
    symmetry_id: int = 0
    source: str = "current_association"


class PoseStatus(str, Enum):
    TRACKED = "TRACKED"
    RECOVERED = "RECOVERED"
    AMBIGUOUS = "AMBIGUOUS"
    QUOTIENT_ONLY = "QUOTIENT_ONLY"
    PREDICTED = "PREDICTED"
    LOST = "LOST"


@dataclass(frozen=True)
class PoseResult:
    status: PoseStatus
    candidates: tuple[PoseHypothesis, ...]
    measurement_timestamp_s: float
    output_timestamp_s: float
    polynomial_calls: int = 0
    samples_tested: int = 0
    roots_real: int = 0
    failure_reason: str | None = None
    timing_ms: tuple[tuple[str, float], ...] = ()
