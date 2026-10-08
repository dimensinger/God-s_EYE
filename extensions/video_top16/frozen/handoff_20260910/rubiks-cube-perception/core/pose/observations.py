"""鲁棒位姿链路的关键点观测合同。"""
from __future__ import annotations

from dataclasses import dataclass, replace
from enum import Enum
import math
from numbers import Integral
from typing import Sequence

import numpy as np


MODEL_KEYPOINT_COUNT = 14
CENTER_MODEL_COUNT = 6
CORNER_MODEL_COUNT = 8
CORNER_MODEL_OFFSET = CENTER_MODEL_COUNT


class KeypointKind(str, Enum):
    CORNER = "corner"
    CENTER = "center"


def model_kind(model_id: int) -> KeypointKind:
    if isinstance(model_id, bool) or not isinstance(model_id, Integral):
        raise TypeError("model_id must be an integer")
    model_id = int(model_id)
    if 0 <= model_id < CENTER_MODEL_COUNT:
        return KeypointKind.CENTER
    if CENTER_MODEL_COUNT <= model_id < MODEL_KEYPOINT_COUNT:
        return KeypointKind.CORNER
    raise IndexError(f"model_id {model_id} outside [0, {MODEL_KEYPOINT_COUNT})")


def model_local_index(model_id: int) -> int:
    kind = model_kind(model_id)
    return int(model_id) if kind is KeypointKind.CENTER else int(model_id) - CORNER_MODEL_OFFSET


def global_model_id(kind: KeypointKind | str, local_index: int) -> int:
    kind = KeypointKind(kind)
    if isinstance(local_index, bool) or not isinstance(local_index, Integral):
        raise TypeError("local model index must be an integer")
    local_index = int(local_index)
    size = CENTER_MODEL_COUNT if kind is KeypointKind.CENTER else CORNER_MODEL_COUNT
    if not 0 <= local_index < size:
        raise IndexError(f"{kind.value} index {local_index} outside [0, {size})")
    return local_index if kind is KeypointKind.CENTER else CORNER_MODEL_OFFSET + local_index


def _probability_vector(values, length: int, name: str) -> np.ndarray:
    result = np.asarray(values, dtype=np.float64).copy()
    if result.shape != (length,) or not np.all(np.isfinite(result)) or np.any(result < 0.0):
        raise ValueError(f"{name} must be a finite nonnegative vector of length {length}")
    total = float(np.sum(result))
    if total <= 0.0:
        raise ValueError(f"{name} must have positive total mass")
    result /= total
    result.setflags(write=False)
    return result


def _covariance(value) -> np.ndarray:
    result = np.asarray(value, dtype=np.float64).copy()
    if result.shape != (2, 2) or not np.all(np.isfinite(result)):
        raise ValueError("keypoint covariance must be a finite 2x2 matrix")
    if not np.allclose(result, result.T, atol=1e-10, rtol=0.0):
        raise ValueError("keypoint covariance must be symmetric")
    eigenvalues = np.linalg.eigvalsh(result)
    if float(np.min(eigenvalues)) <= 0.0:
        raise ValueError("keypoint covariance must be positive definite")
    result.setflags(write=False)
    return result


def _prediction_covariance(value) -> np.ndarray:
    """Validate a projected-state covariance without altering its spectrum.

    A measurement covariance must be positive definite because it is inverted
    for whitening.  A propagated prediction covariance is only added to that
    measurement covariance and may legitimately be zero or rank deficient.
    Upstream propagation explicitly symmetrizes this matrix, so exact symmetry
    is part of this boundary contract.  Even a tiny negative eigenvalue is
    rejected: accepting it could make the sum indefinite when measurement
    noise is smaller.  The supplied matrix is neither jittered nor clipped.
    """
    result = np.asarray(value, dtype=np.float64).copy()
    if result.shape != (2, 2) or not np.all(np.isfinite(result)):
        raise ValueError("prediction covariance must be a finite 2x2 matrix")
    if not np.array_equal(result, result.T):
        raise ValueError("prediction covariance must be symmetric")
    if float(np.min(np.linalg.eigvalsh(result))) < 0.0:
        raise ValueError("prediction covariance must be positive semidefinite")
    result.setflags(write=False)
    return result


@dataclass(frozen=True)
class KeypointCandidate:
    """一个原图像素坐标中的候选点。

    ``covariance_calibrated=False`` 表示协方差只是启动参考值，不能在报告中称为
    已由“约5px误差”推导出的真实sigma。
    """

    candidate_id: int
    xy_full_px: np.ndarray
    covariance_full_px2: np.ndarray
    kind: KeypointKind
    kind_probability: np.ndarray
    identity_probability: np.ndarray
    detector_confidence: float
    source: str
    duplicate_group_id: int | None
    timestamp_s: float
    covariance_calibrated: bool = False
    hard_identity: int | None = None

    def __post_init__(self):
        if isinstance(self.candidate_id, bool) or not isinstance(self.candidate_id, Integral):
            raise TypeError("candidate_id must be an integer")
        if int(self.candidate_id) < 0:
            raise ValueError("candidate_id must be nonnegative")
        xy = np.asarray(self.xy_full_px, dtype=np.float64).copy()
        if xy.shape != (2,) or not np.all(np.isfinite(xy)):
            raise ValueError("xy_full_px must be a finite two-vector")
        xy.setflags(write=False)
        kind = KeypointKind(self.kind)
        confidence = float(self.detector_confidence)
        if not math.isfinite(confidence) or not 0.0 <= confidence <= 1.0:
            raise ValueError("detector_confidence must be finite and in [0, 1]")
        timestamp = float(self.timestamp_s)
        if not math.isfinite(timestamp):
            raise ValueError("timestamp_s must be finite")
        if not isinstance(self.source, str) or not self.source:
            raise ValueError("source must be a nonempty string")
        if self.duplicate_group_id is not None:
            if (isinstance(self.duplicate_group_id, bool)
                    or not isinstance(self.duplicate_group_id, Integral)):
                raise TypeError("duplicate_group_id must be an integer or None")
            if int(self.duplicate_group_id) < 0:
                raise ValueError("duplicate_group_id must be nonnegative")
        hard_identity = self.hard_identity
        if hard_identity is not None:
            if model_kind(hard_identity) is not kind:
                raise ValueError("hard identity conflicts with candidate kind")
            hard_identity = int(hard_identity)
        object.__setattr__(self, "candidate_id", int(self.candidate_id))
        object.__setattr__(self, "xy_full_px", xy)
        object.__setattr__(self, "covariance_full_px2", _covariance(self.covariance_full_px2))
        object.__setattr__(self, "kind", kind)
        object.__setattr__(self, "kind_probability",
                           _probability_vector(self.kind_probability, 2, "kind_probability"))
        object.__setattr__(self, "identity_probability",
                           _probability_vector(self.identity_probability, MODEL_KEYPOINT_COUNT,
                                               "identity_probability"))
        object.__setattr__(self, "detector_confidence", confidence)
        object.__setattr__(self, "duplicate_group_id",
                           None if self.duplicate_group_id is None else int(self.duplicate_group_id))
        object.__setattr__(self, "timestamp_s", timestamp)
        object.__setattr__(self, "hard_identity", hard_identity)

    @property
    def kind_index(self) -> int:
        return 0 if self.kind is KeypointKind.CORNER else 1


def isotropic_candidate(*, candidate_id: int, xy_full_px, kind: KeypointKind | str,
                        sigma_reference_px: float, detector_confidence: float,
                        identity_probability=None, hard_identity: int | None = None,
                        source: str = "detector", duplicate_group_id: int | None = None,
                        timestamp_s: float = 0.0) -> KeypointCandidate:
    """构造明确标为未校准的各向同性启动观测。"""
    sigma = float(sigma_reference_px)
    if not math.isfinite(sigma) or sigma <= 0.0:
        raise ValueError("sigma_reference_px must be positive and finite")
    kind = KeypointKind(kind)
    kind_probability = np.array([1.0, 0.0] if kind is KeypointKind.CORNER else [0.0, 1.0])
    if identity_probability is None:
        identity_probability = np.zeros(MODEL_KEYPOINT_COUNT)
        valid = range(CENTER_MODEL_COUNT) if kind is KeypointKind.CENTER \
            else range(CORNER_MODEL_OFFSET, MODEL_KEYPOINT_COUNT)
        identity_probability[list(valid)] = 1.0
    return KeypointCandidate(
        candidate_id=candidate_id,
        xy_full_px=xy_full_px,
        covariance_full_px2=np.eye(2) * sigma * sigma,
        kind=kind,
        kind_probability=kind_probability,
        identity_probability=identity_probability,
        detector_confidence=detector_confidence,
        source=source,
        duplicate_group_id=duplicate_group_id,
        timestamp_s=timestamp_s,
        covariance_calibrated=False,
        hard_identity=hard_identity,
    )


def transform_candidate_affine(candidate: KeypointCandidate, full_from_input) -> KeypointCandidate:
    """把ROI/letterbox坐标和协方差一同仿射还原到原图。"""
    matrix = np.asarray(full_from_input, dtype=np.float64)
    if matrix.shape == (3, 3):
        if not np.allclose(matrix[2], [0.0, 0.0, 1.0], atol=1e-12, rtol=0.0):
            raise ValueError("only affine coordinate restoration is supported")
        matrix = matrix[:2]
    if matrix.shape != (2, 3) or not np.all(np.isfinite(matrix)):
        raise ValueError("full_from_input must be a finite 2x3 affine matrix")
    linear = matrix[:, :2]
    xy = linear @ candidate.xy_full_px + matrix[:, 2]
    covariance = linear @ candidate.covariance_full_px2 @ linear.T
    return replace(candidate, xy_full_px=xy, covariance_full_px2=covariance)


@dataclass(frozen=True)
class ModelProjection:
    """Projected model point with an optional finite symmetric PSD covariance."""

    model_id: int
    xy_full_px: np.ndarray
    visible: bool = True
    prediction_covariance_px2: np.ndarray | None = None

    def __post_init__(self):
        model_kind(self.model_id)
        xy = np.asarray(self.xy_full_px, dtype=np.float64).copy()
        if xy.shape != (2,) or not np.all(np.isfinite(xy)):
            raise ValueError("model projection must be a finite two-vector")
        xy.setflags(write=False)
        prediction = self.prediction_covariance_px2
        if prediction is not None:
            prediction = _prediction_covariance(prediction)
        object.__setattr__(self, "model_id", int(self.model_id))
        object.__setattr__(self, "xy_full_px", xy)
        object.__setattr__(self, "visible", bool(self.visible))
        object.__setattr__(self, "prediction_covariance_px2", prediction)
