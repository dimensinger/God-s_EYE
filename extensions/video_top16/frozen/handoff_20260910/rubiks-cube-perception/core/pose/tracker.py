"""不读取未来帧的轻量位姿跟踪状态机。"""
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import math

import numpy as np

from .hypotheses import PoseState, PoseStatus
from .refinement import so3_exp


def _read_only_array(value, shape, name: str, *, boolean: bool = False) -> np.ndarray:
    dtype = bool if boolean else np.float64
    result = np.asarray(value, dtype=dtype).copy()
    if result.shape != shape or (not boolean and not np.all(np.isfinite(result))):
        raise ValueError(f"{name} must have shape {shape} and contain finite values")
    result.setflags(write=False)
    return result


def _validate_covariance(value) -> np.ndarray:
    covariance = _read_only_array(value, (8, 8), "state covariance")
    if not np.allclose(covariance, covariance.T, atol=1e-10, rtol=0.0):
        raise ValueError("state covariance must be symmetric")
    if float(np.min(np.linalg.eigvalsh(covariance))) < -1e-12:
        raise ValueError("state covariance must be positive semidefinite")
    return covariance


def _finite_time(value: float, name: str) -> float:
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{name} must be finite")
    return result


@dataclass(frozen=True)
class FrameContext:
    frame_id: int
    capture_timestamp_s: float
    measurement_timestamp_s: float
    output_timestamp_s: float

    def __post_init__(self):
        if isinstance(self.frame_id, bool) or not isinstance(self.frame_id, int):
            raise TypeError("frame_id must be an integer")
        if self.frame_id < 0:
            raise ValueError("frame_id must be nonnegative")
        capture = _finite_time(self.capture_timestamp_s, "capture_timestamp_s")
        measurement = _finite_time(self.measurement_timestamp_s,
                                   "measurement_timestamp_s")
        output = _finite_time(self.output_timestamp_s, "output_timestamp_s")
        if measurement > output or capture > output:
            raise ValueError("frame timestamps cannot lie after output_timestamp_s")
        object.__setattr__(self, "capture_timestamp_s", capture)
        object.__setattr__(self, "measurement_timestamp_s", measurement)
        object.__setattr__(self, "output_timestamp_s", output)


class MeasurementRefinementState(str, Enum):
    RAW = "RAW"
    REFINED = "REFINED"


@dataclass(frozen=True)
class PoseMeasurement:
    frame_id: int
    measurement_timestamp_s: float
    state: PoseState
    covariance: np.ndarray
    observable_mask: np.ndarray
    confidence: float
    refinement_state: MeasurementRefinementState
    online_gate_passed: bool
    data_evidence: bool
    source: str = "robust_pose"

    def __post_init__(self):
        if isinstance(self.frame_id, bool) or not isinstance(self.frame_id, int):
            raise TypeError("measurement frame_id must be an integer")
        if self.frame_id < 0:
            raise ValueError("measurement frame_id must be nonnegative")
        timestamp = _finite_time(self.measurement_timestamp_s,
                                 "measurement_timestamp_s")
        confidence = float(self.confidence)
        if not math.isfinite(confidence) or not 0.0 <= confidence <= 1.0:
            raise ValueError("measurement confidence must be in [0, 1]")
        if not isinstance(self.source, str) or not self.source:
            raise ValueError("measurement source must be nonempty")
        object.__setattr__(self, "measurement_timestamp_s", timestamp)
        object.__setattr__(self, "covariance", _validate_covariance(self.covariance))
        object.__setattr__(self, "observable_mask",
                           _read_only_array(self.observable_mask, (8,),
                                            "observable_mask", boolean=True))
        object.__setattr__(self, "confidence", confidence)
        object.__setattr__(self, "refinement_state",
                           MeasurementRefinementState(self.refinement_state))
        object.__setattr__(self, "online_gate_passed", bool(self.online_gate_passed))
        object.__setattr__(self, "data_evidence", bool(self.data_evidence))


class TrackerDecision(str, Enum):
    FRESH = "FRESH"
    TRACK = "TRACK"
    PREDICT = "PREDICT"
    ABSTAIN = "ABSTAIN"


@dataclass(frozen=True)
class TrackerConfig:
    minimum_measurement_confidence: float = 0.6
    minimum_observable_rank: int = 8
    max_prediction_age_ms: float = 100.0
    velocity_smoothing: float = 0.5
    max_rotation_speed_rad_s: float = math.radians(720.0)
    max_translation_speed_per_s: float = 20.0
    max_layer_speed_rad_s: float = math.radians(1440.0)
    layer_angle_limit_rad: float = math.pi / 4.0
    process_variance_per_s: tuple[float, ...] = (
        math.radians(2.0) ** 2, math.radians(2.0) ** 2, math.radians(2.0) ** 2,
        0.01 ** 2, 0.01 ** 2, 0.02 ** 2,
        math.radians(4.0) ** 2, math.radians(4.0) ** 2,
    )
    maximum_prediction_variance: tuple[float, ...] = (
        math.radians(20.0) ** 2, math.radians(20.0) ** 2, math.radians(20.0) ** 2,
        0.25 ** 2, 0.25 ** 2, 0.5 ** 2,
        math.radians(30.0) ** 2, math.radians(30.0) ** 2,
    )

    def __post_init__(self):
        if not 0.0 <= self.minimum_measurement_confidence <= 1.0:
            raise ValueError("minimum measurement confidence must be in [0, 1]")
        if not 1 <= self.minimum_observable_rank <= 8:
            raise ValueError("minimum observable rank must be in [1, 8]")
        for name in ("max_prediction_age_ms", "max_rotation_speed_rad_s",
                     "max_translation_speed_per_s", "max_layer_speed_rad_s",
                     "layer_angle_limit_rad"):
            if not math.isfinite(float(getattr(self, name))) or getattr(self, name) <= 0.0:
                raise ValueError(f"{name} must be positive and finite")
        if not 0.0 <= self.velocity_smoothing <= 1.0:
            raise ValueError("velocity_smoothing must be in [0, 1]")
        process = np.asarray(self.process_variance_per_s, dtype=np.float64)
        maximum = np.asarray(self.maximum_prediction_variance, dtype=np.float64)
        if (process.shape != (8,) or maximum.shape != (8,)
                or np.any(process < 0.0) or np.any(maximum <= 0.0)
                or not np.all(np.isfinite(process)) or not np.all(np.isfinite(maximum))):
            raise ValueError("process and maximum variances must be finite eight-vectors")


@dataclass(frozen=True)
class TrackerOutput:
    frame_id: int
    status: PoseStatus
    decision: TrackerDecision
    state: PoseState | None
    covariance: np.ndarray | None
    pose_timestamp_s: float | None
    last_measurement_frame_id: int | None
    last_measurement_timestamp_s: float | None
    output_timestamp_s: float
    measurement_age_ms: float | None
    used_current_measurement: bool
    angles_observed_from_current_data: bool
    requires_cold_recovery: bool
    reason: str | None = None


@dataclass(frozen=True)
class MeasurementTimePrior:
    """Read-only prediction for association before processing this frame."""
    state: PoseState
    covariance: np.ndarray
    timestamp_s: float
    last_measurement_frame_id: int
    last_measurement_timestamp_s: float
    measurement_age_ms: float
    source: str = "PREDICTION_FROM_PREVIOUS_ACCEPTED_MEASUREMENT"


@dataclass
class _Track:
    state: PoseState
    covariance: np.ndarray
    measurement_frame_id: int
    measurement_timestamp_s: float
    rotation_velocity: np.ndarray
    translation_velocity: np.ndarray
    layer_velocity: np.ndarray
    usable: bool = True


def _so3_log(rotation: np.ndarray) -> np.ndarray:
    cosine = min(1.0, max(-1.0, (float(np.trace(rotation)) - 1.0) * 0.5))
    angle = math.acos(cosine)
    vee = np.array([rotation[2, 1] - rotation[1, 2],
                    rotation[0, 2] - rotation[2, 0],
                    rotation[1, 0] - rotation[0, 1]]) * 0.5
    if angle < 1e-8:
        return vee
    return vee * (angle / math.sin(angle))


def _clip_norm(vector: np.ndarray, maximum: float) -> np.ndarray:
    norm = float(np.linalg.norm(vector))
    if norm <= maximum or norm == 0.0:
        return vector
    return vector * (maximum / norm)


class CausalPoseTracker:
    """显式区分当前测量、短时预测和拒绝输出。"""

    def __init__(self, config: TrackerConfig = TrackerConfig()):
        self.config = config
        self._track: _Track | None = None
        self._last_frame_id: int | None = None
        self._last_frame_measurement_timestamp_s: float | None = None
        self._last_output_timestamp_s: float | None = None

    def reset(self) -> None:
        self._track = None
        self._last_frame_id = None
        self._last_frame_measurement_timestamp_s = None
        self._last_output_timestamp_s = None

    @property
    def has_usable_prior(self) -> bool:
        return self._track is not None and self._track.usable

    def predict_for_measurement(self, timestamp_s: float) -> MeasurementTimePrior | None:
        """Read a causal prior without consuming or updating a frame.

        This cannot make predictions into new measurements. ``process`` still
        accepts only explicitly refined, gated current data, and owns the
        monotonic frame-ID/timestamp checks.
        """
        timestamp = _finite_time(timestamp_s, "measurement_timestamp_s")
        track = self._track
        if track is None or not track.usable:
            return None
        age_ms = (timestamp-track.measurement_timestamp_s)*1000.0
        if age_ms < 0:
            raise ValueError("cannot predict before the last accepted measurement")
        if age_ms > self.config.max_prediction_age_ms:
            return None
        predicted = self._predict_track(timestamp)
        if predicted is None:
            return None
        state, covariance = predicted
        if np.any(np.diag(covariance) > np.asarray(self.config.maximum_prediction_variance)):
            return None
        covariance.setflags(write=False)
        return MeasurementTimePrior(state, covariance, timestamp,
            track.measurement_frame_id, track.measurement_timestamp_s, age_ms)

    def _validate_causality(self, frame: FrameContext,
                            measurement: PoseMeasurement | None) -> None:
        if self._last_frame_id is not None and frame.frame_id <= self._last_frame_id:
            raise ValueError("frame_id must increase strictly; future frames cannot be replayed")
        if (self._last_frame_measurement_timestamp_s is not None
                and frame.measurement_timestamp_s < self._last_frame_measurement_timestamp_s):
            raise ValueError("measurement timestamps must be nondecreasing")
        if (self._last_output_timestamp_s is not None
                and frame.output_timestamp_s < self._last_output_timestamp_s):
            raise ValueError("output timestamps must be nondecreasing")
        if measurement is not None:
            if measurement.frame_id != frame.frame_id:
                raise ValueError("a tracker update may only use the current frame measurement")
            if not math.isclose(measurement.measurement_timestamp_s,
                                frame.measurement_timestamp_s,
                                rel_tol=0.0, abs_tol=1e-9):
                raise ValueError("measurement timestamp does not match the current frame")
            if measurement.measurement_timestamp_s > frame.output_timestamp_s:
                raise ValueError("future measurements cannot update a causal tracker")

    def _measurement_rejection(self, measurement: PoseMeasurement) -> str | None:
        if measurement.refinement_state is not MeasurementRefinementState.REFINED:
            return "MEASUREMENT_NOT_REFINED"
        if not measurement.online_gate_passed:
            return "ONLINE_GATE_REJECTED"
        if not measurement.data_evidence:
            return "NO_CURRENT_DATA_EVIDENCE"
        if measurement.confidence < self.config.minimum_measurement_confidence:
            return "MEASUREMENT_CONFIDENCE_BELOW_THRESHOLD"
        if int(np.count_nonzero(measurement.observable_mask)) < self.config.minimum_observable_rank:
            return "CURRENT_DATA_NOT_FULLY_OBSERVABLE"
        if np.any(np.diag(measurement.covariance)
                  > np.asarray(self.config.maximum_prediction_variance)):
            return "MEASUREMENT_COVARIANCE_ABOVE_THRESHOLD"
        if np.any(np.abs(measurement.state.theta_rad) > self.config.layer_angle_limit_rad):
            return "LAYER_ANGLE_REQUIRES_IDENTITY_TRANSITION"
        return None

    def _predict_track(self, timestamp_s: float) -> tuple[PoseState, np.ndarray] | None:
        track = self._track
        if track is None or not track.usable:
            return None
        delta_time = timestamp_s - track.measurement_timestamp_s
        if delta_time < -1e-12:
            raise ValueError("cannot predict backward before the last accepted measurement")
        theta = track.state.theta_rad + track.layer_velocity * delta_time
        if np.any(np.abs(theta) > self.config.layer_angle_limit_rad):
            return None
        state = PoseState(
            rotation=so3_exp(track.rotation_velocity * delta_time) @ track.state.rotation,
            translation=track.state.translation + track.translation_velocity * delta_time,
            theta_rad=theta,
            axis=track.state.axis,
            facelet_state_id=track.state.facelet_state_id,
        )
        process = np.asarray(self.config.process_variance_per_s)
        covariance = track.covariance + np.diag(process * max(0.0, delta_time))
        return state, covariance

    def _accept_measurement(self, measurement: PoseMeasurement) -> bool:
        previous = self._track
        had_usable_prior = previous is not None and previous.usable
        rotation_velocity = np.zeros(3)
        translation_velocity = np.zeros(3)
        layer_velocity = np.zeros(2)
        if (had_usable_prior
                and measurement.state.axis == previous.state.axis
                and measurement.state.facelet_state_id == previous.state.facelet_state_id):
            delta_time = measurement.measurement_timestamp_s - previous.measurement_timestamp_s
            if delta_time > 1e-9:
                estimated_rotation = _so3_log(
                    measurement.state.rotation @ previous.state.rotation.T
                ) / delta_time
                estimated_translation = (
                    measurement.state.translation - previous.state.translation
                ) / delta_time
                estimated_layer = (
                    measurement.state.theta_rad - previous.state.theta_rad
                ) / delta_time
                alpha = self.config.velocity_smoothing
                rotation_velocity = (
                    alpha * estimated_rotation + (1.0 - alpha) * previous.rotation_velocity
                )
                translation_velocity = (
                    alpha * estimated_translation + (1.0 - alpha) * previous.translation_velocity
                )
                layer_velocity = alpha * estimated_layer + (1.0 - alpha) * previous.layer_velocity
                rotation_velocity = _clip_norm(
                    rotation_velocity, self.config.max_rotation_speed_rad_s
                )
                translation_velocity = _clip_norm(
                    translation_velocity, self.config.max_translation_speed_per_s
                )
                layer_velocity = np.clip(
                    layer_velocity, -self.config.max_layer_speed_rad_s,
                    self.config.max_layer_speed_rad_s,
                )
        self._track = _Track(
            state=measurement.state,
            covariance=np.asarray(measurement.covariance).copy(),
            measurement_frame_id=measurement.frame_id,
            measurement_timestamp_s=measurement.measurement_timestamp_s,
            rotation_velocity=rotation_velocity,
            translation_velocity=translation_velocity,
            layer_velocity=layer_velocity,
            usable=True,
        )
        return had_usable_prior

    def _output(self, frame: FrameContext, *, status: PoseStatus,
                decision: TrackerDecision, state: PoseState | None,
                covariance: np.ndarray | None, pose_timestamp_s: float | None,
                used_current_measurement: bool, angles_observed: bool,
                requires_cold_recovery: bool, reason: str | None) -> TrackerOutput:
        track = self._track
        last_timestamp = None if track is None else track.measurement_timestamp_s
        age = (None if last_timestamp is None else
               max(0.0, (frame.output_timestamp_s - last_timestamp) * 1000.0))
        if covariance is not None:
            covariance = np.asarray(covariance, dtype=np.float64).copy()
            covariance.setflags(write=False)
        return TrackerOutput(
            frame_id=frame.frame_id, status=status, decision=decision, state=state,
            covariance=covariance, pose_timestamp_s=pose_timestamp_s,
            last_measurement_frame_id=(None if track is None
                                       else track.measurement_frame_id),
            last_measurement_timestamp_s=last_timestamp,
            output_timestamp_s=frame.output_timestamp_s,
            measurement_age_ms=age,
            used_current_measurement=used_current_measurement,
            angles_observed_from_current_data=angles_observed,
            requires_cold_recovery=requires_cold_recovery,
            reason=reason,
        )

    def process(self, frame: FrameContext,
                measurement: PoseMeasurement | None = None) -> TrackerOutput:
        self._validate_causality(frame, measurement)
        rejection = None if measurement is None else self._measurement_rejection(measurement)
        if (measurement is not None and rejection is None
                and (frame.output_timestamp_s - measurement.measurement_timestamp_s) * 1000.0
                > self.config.max_prediction_age_ms):
            rejection = "CURRENT_MEASUREMENT_TOO_OLD"
        if measurement is not None and rejection is None:
            had_prior = self._accept_measurement(measurement)
            result = self._output(
                frame,
                status=PoseStatus.TRACKED if had_prior else PoseStatus.RECOVERED,
                decision=TrackerDecision.TRACK if had_prior else TrackerDecision.FRESH,
                state=measurement.state, covariance=measurement.covariance,
                pose_timestamp_s=measurement.measurement_timestamp_s,
                used_current_measurement=True,
                angles_observed=bool(np.all(measurement.observable_mask[6:8])),
                requires_cold_recovery=False, reason=None,
            )
        else:
            track = self._track
            age_ms = (math.inf if track is None else
                      (frame.output_timestamp_s - track.measurement_timestamp_s) * 1000.0)
            prediction = None
            prediction_reason = rejection or "NO_CURRENT_MEASUREMENT"
            if track is not None and track.usable and age_ms <= self.config.max_prediction_age_ms:
                prediction = self._predict_track(frame.output_timestamp_s)
            if prediction is not None:
                predicted_state, predicted_covariance = prediction
                if np.all(np.diag(predicted_covariance)
                          <= np.asarray(self.config.maximum_prediction_variance)):
                    result = self._output(
                        frame, status=PoseStatus.PREDICTED,
                        decision=TrackerDecision.PREDICT,
                        state=predicted_state, covariance=predicted_covariance,
                        pose_timestamp_s=frame.output_timestamp_s,
                        used_current_measurement=False, angles_observed=False,
                        requires_cold_recovery=False, reason=prediction_reason,
                    )
                else:
                    track.usable = False
                    result = self._output(
                        frame, status=PoseStatus.LOST, decision=TrackerDecision.ABSTAIN,
                        state=None, covariance=None, pose_timestamp_s=None,
                        used_current_measurement=False, angles_observed=False,
                        requires_cold_recovery=True,
                        reason="PREDICTION_COVARIANCE_ABOVE_THRESHOLD",
                    )
            else:
                if (measurement is not None
                        and rejection == "CURRENT_DATA_NOT_FULLY_OBSERVABLE"):
                    if track is not None:
                        track.usable = False
                    result = self._output(
                        frame, status=PoseStatus.QUOTIENT_ONLY,
                        decision=TrackerDecision.ABSTAIN,
                        state=None, covariance=None, pose_timestamp_s=None,
                        used_current_measurement=True, angles_observed=False,
                        requires_cold_recovery=True,
                        reason="CURRENT_DATA_NOT_FULLY_OBSERVABLE",
                    )
                elif track is not None:
                    was_usable = track.usable
                    track.usable = False
                    if age_ms > self.config.max_prediction_age_ms:
                        reason = "PREDICTION_TOO_OLD"
                    elif was_usable:
                        reason = "PREDICTION_REQUIRES_IDENTITY_TRANSITION"
                    else:
                        reason = "TRACK_ALREADY_LOST"
                    result = self._output(
                        frame, status=PoseStatus.LOST, decision=TrackerDecision.ABSTAIN,
                        state=None, covariance=None, pose_timestamp_s=None,
                        used_current_measurement=False, angles_observed=False,
                        requires_cold_recovery=True, reason=reason,
                    )
                else:
                    reason = rejection or "COLD_UNKNOWN_CORRESPONDENCE_NOT_CONNECTED"
                    result = self._output(
                        frame, status=PoseStatus.LOST, decision=TrackerDecision.ABSTAIN,
                        state=None, covariance=None, pose_timestamp_s=None,
                        used_current_measurement=False, angles_observed=False,
                        requires_cold_recovery=True, reason=reason,
                    )
        self._last_frame_id = frame.frame_id
        self._last_frame_measurement_timestamp_s = frame.measurement_timestamp_s
        self._last_output_timestamp_s = frame.output_timestamp_s
        return result
