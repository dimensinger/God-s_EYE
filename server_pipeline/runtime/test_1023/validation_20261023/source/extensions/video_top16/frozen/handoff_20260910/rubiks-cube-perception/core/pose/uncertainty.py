"""Data-only local information for one fixed pose/association hypothesis.

The report in this module is deliberately narrower than an online confidence
score.  It relinearizes the *current* point and optional edge observations at
the supplied final state, applies the same whitened block-Huber weights as the
pose refiner, and contains no temporal prior or Levenberg--Marquardt damping.
Consequently it describes only the local mode selected by the caller.  It
cannot measure a competing discrete identity or symmetry mode.

``edge_id`` currently has no calibrated correlation model in
``EdgeObservation``.  The per-sample matrix is therefore retained for an exact
audit of the refinement objective, while the evidence matrix first removes
exact duplicate samples and gives every ``edge_id`` group unit total row
weight.  This group weighting is an uncalibrated reference, not a guaranteed
bound for arbitrary within-edge correlation.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Sequence

import numpy as np

from .association import AssociationResult
from .edge_observations import EdgeObservation, validate_edge_observations
from .hypotheses import PoseState
from .observations import KeypointCandidate, model_kind
from .refinement import (
    CameraModel,
    RefinementConfig,
    linearize_edge_observation,
    linearize_observation,
)


_STATE_DIMENSION = 8


def _read_only_array(value, shape, name: str) -> np.ndarray:
    result = np.asarray(value, dtype=np.float64).copy()
    if result.shape != shape or not np.all(np.isfinite(result)):
        raise ValueError(f"{name} must be finite with shape {shape}")
    result.setflags(write=False)
    return result


def _read_only_symmetric(value, name: str, *, positive_semidefinite: bool) -> np.ndarray:
    result = _read_only_array(value, (_STATE_DIMENSION, _STATE_DIMENSION), name)
    if not np.allclose(result, result.T, atol=1e-10, rtol=1e-12):
        raise ValueError(f"{name} must be symmetric")
    if positive_semidefinite:
        scale = max(1.0, float(np.linalg.norm(result, ord=2)))
        if float(np.min(np.linalg.eigvalsh(result))) < -1e-12 * scale:
            raise ValueError(f"{name} must be positive semidefinite")
    return result


@dataclass(frozen=True)
class PoseDataInformation:
    """Local eight-parameter information for one fixed discrete hypothesis.

    ``information_matrix`` is the physical-parameter matrix used for evidence
    diagnostics.  Point rows enter exactly once.  Edge rows use the documented
    duplicate removal and group normalization.  ``refinement_information_matrix``
    instead reproduces the refiner's per-sample IRLS matrix exactly.

    ``local_covariance`` is present only when the scaled data Jacobian has rank
    eight.  No rank-deficient pseudoinverse is exposed as an 8-D covariance.
    ``variance_inputs_calibrated`` audits the point/edge input flags, while
    ``covariance_calibrated`` deliberately remains false: an IRLS inverse has
    not been validated for state-space probability coverage and does not
    certify online tracker acceptance.
    """

    information_matrix: np.ndarray
    refinement_information_matrix: np.ndarray
    scaled_information_matrix: np.ndarray
    parameter_scales: np.ndarray
    scaled_jacobian_singular_values: np.ndarray
    scaled_nullspace_basis: np.ndarray
    physical_nullspace_basis: np.ndarray
    rank: int
    rank_tolerance: float
    scaled_jacobian_condition_number: float
    scaled_information_condition_number: float
    observable_subspace_condition_number: float | None
    local_covariance: np.ndarray | None
    variance_inputs_calibrated: bool
    covariance_calibrated: bool
    covariance_label: str
    measurement_timestamp_s: float | None
    matched_point_count: int
    edge_observation_count: int
    edge_group_count: int
    exact_duplicate_edge_count: int
    point_huber_downweighted_count: int
    edge_huber_downweighted_count: int
    uncalibrated_point_covariance_count: int
    uncalibrated_edge_variance_count: int
    edge_groups_without_correlation_calibration_count: int
    local_single_mode_only: bool = True
    includes_temporal_prior: bool = False
    includes_damping: bool = False
    uses_ground_truth: bool = False
    certified_for_online_acceptance: bool = False

    def __post_init__(self):
        information = _read_only_symmetric(
            self.information_matrix, "information_matrix", positive_semidefinite=True
        )
        refinement = _read_only_symmetric(
            self.refinement_information_matrix,
            "refinement_information_matrix",
            positive_semidefinite=True,
        )
        scaled = _read_only_symmetric(
            self.scaled_information_matrix,
            "scaled_information_matrix",
            positive_semidefinite=True,
        )
        scales = _read_only_array(self.parameter_scales, (_STATE_DIMENSION,),
                                  "parameter_scales")
        if np.any(scales <= 0.0):
            raise ValueError("parameter_scales must be positive")
        singular = _read_only_array(
            self.scaled_jacobian_singular_values,
            (_STATE_DIMENSION,),
            "scaled_jacobian_singular_values",
        )
        if np.any(singular < 0.0) or np.any(singular[:-1] < singular[1:]):
            raise ValueError("singular values must be nonnegative and descending")
        if isinstance(self.rank, bool) or not isinstance(self.rank, int):
            raise TypeError("rank must be an integer")
        if not 0 <= self.rank <= _STATE_DIMENSION:
            raise ValueError("rank must be in [0, 8]")
        nullity = _STATE_DIMENSION - self.rank
        scaled_nullspace = _read_only_array(
            self.scaled_nullspace_basis,
            (_STATE_DIMENSION, nullity),
            "scaled_nullspace_basis",
        )
        physical_nullspace = _read_only_array(
            self.physical_nullspace_basis,
            (_STATE_DIMENSION, nullity),
            "physical_nullspace_basis",
        )
        tolerance = float(self.rank_tolerance)
        if not math.isfinite(tolerance) or tolerance < 0.0:
            raise ValueError("rank_tolerance must be finite and nonnegative")
        for name in (
                "scaled_jacobian_condition_number",
                "scaled_information_condition_number"):
            value = float(getattr(self, name))
            if math.isnan(value) or value < 1.0:
                raise ValueError(f"{name} must be at least one or infinity")
        observable_condition = self.observable_subspace_condition_number
        if observable_condition is not None:
            observable_condition = float(observable_condition)
            if not math.isfinite(observable_condition) or observable_condition < 1.0:
                raise ValueError(
                    "observable_subspace_condition_number must be finite and at least one"
                )
        covariance = self.local_covariance
        if covariance is not None:
            covariance = _read_only_symmetric(
                covariance, "local_covariance", positive_semidefinite=True
            )
            if self.rank != _STATE_DIMENSION:
                raise ValueError("rank-deficient reports cannot contain an 8-D covariance")
        elif self.rank == _STATE_DIMENSION:
            raise ValueError("a full-rank report must contain local_covariance")
        if self.covariance_calibrated:
            raise ValueError(
                "local IRLS inverse is not a calibrated state covariance"
            )
        if not isinstance(self.covariance_label, str) or not self.covariance_label:
            raise ValueError("covariance_label must be nonempty")
        timestamp = self.measurement_timestamp_s
        if timestamp is not None:
            timestamp = float(timestamp)
            if not math.isfinite(timestamp):
                raise ValueError("measurement_timestamp_s must be finite or None")
        for name in (
                "matched_point_count", "edge_observation_count", "edge_group_count",
                "exact_duplicate_edge_count", "point_huber_downweighted_count",
                "edge_huber_downweighted_count", "uncalibrated_point_covariance_count",
                "uncalibrated_edge_variance_count",
                "edge_groups_without_correlation_calibration_count"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(f"{name} must be a nonnegative integer")
        if self.point_huber_downweighted_count > self.matched_point_count:
            raise ValueError("point downweight count exceeds matched points")
        if self.edge_huber_downweighted_count > self.edge_observation_count:
            raise ValueError("edge downweight count exceeds edge observations")
        if self.exact_duplicate_edge_count > self.edge_observation_count:
            raise ValueError("duplicate edge count exceeds edge observations")
        if self.edge_groups_without_correlation_calibration_count > self.edge_group_count:
            raise ValueError("uncalibrated edge-group count exceeds edge groups")
        if not self.local_single_mode_only:
            raise ValueError("this report can only describe one local mode")
        if self.includes_temporal_prior or self.includes_damping:
            raise ValueError("data-only information cannot include a prior or damping")
        if self.uses_ground_truth:
            raise ValueError("online data information cannot use ground truth")
        if self.certified_for_online_acceptance:
            raise ValueError(
                "this local reference is not a calibrated online acceptance gate"
            )
        object.__setattr__(self, "information_matrix", information)
        object.__setattr__(self, "refinement_information_matrix", refinement)
        object.__setattr__(self, "scaled_information_matrix", scaled)
        object.__setattr__(self, "parameter_scales", scales)
        object.__setattr__(self, "scaled_jacobian_singular_values", singular)
        object.__setattr__(self, "scaled_nullspace_basis", scaled_nullspace)
        object.__setattr__(self, "physical_nullspace_basis", physical_nullspace)
        object.__setattr__(self, "rank_tolerance", tolerance)
        object.__setattr__(self, "scaled_jacobian_condition_number",
                           float(self.scaled_jacobian_condition_number))
        object.__setattr__(self, "scaled_information_condition_number",
                           float(self.scaled_information_condition_number))
        object.__setattr__(self, "observable_subspace_condition_number",
                           observable_condition)
        object.__setattr__(self, "local_covariance", covariance)
        object.__setattr__(self, "variance_inputs_calibrated",
                           bool(self.variance_inputs_calibrated))
        object.__setattr__(self, "covariance_calibrated",
                           bool(self.covariance_calibrated))
        object.__setattr__(self, "measurement_timestamp_s", timestamp)

    @property
    def nullity(self) -> int:
        return _STATE_DIMENSION - self.rank


def _point_rows(
        state: PoseState,
        candidates: Sequence[KeypointCandidate],
        association: AssociationResult,
        camera: CameraModel,
        huber_delta: float,
        ) -> tuple[np.ndarray, int, int]:
    candidates_by_id: dict[int, KeypointCandidate] = {}
    for candidate in candidates:
        if not isinstance(candidate, KeypointCandidate):
            raise TypeError("every candidate must be a KeypointCandidate")
        if candidate.candidate_id in candidates_by_id:
            raise ValueError("candidate_id values must be unique")
        candidates_by_id[candidate.candidate_id] = candidate

    rows: list[np.ndarray] = []
    downweighted = 0
    uncalibrated = 0
    seen_duplicate_groups: set[int] = set()
    for match in association.matches:
        candidate = candidates_by_id.get(match.candidate_id)
        if candidate is None:
            raise ValueError(
                f"association references missing candidate {match.candidate_id}"
            )
        if candidate.kind is not model_kind(match.model_id):
            raise ValueError("association contains a cross-type match")
        if candidate.hard_identity is not None and candidate.hard_identity != match.model_id:
            raise ValueError("association violates a hard identity")
        if candidate.duplicate_group_id != match.duplicate_group_id:
            raise ValueError(
                "association duplicate_group_id does not match the candidate"
            )
        if candidate.duplicate_group_id is not None:
            if candidate.duplicate_group_id in seen_duplicate_groups:
                raise ValueError("matched candidates repeat one duplicate group")
            seen_duplicate_groups.add(candidate.duplicate_group_id)
        linearization = linearize_observation(
            state, match.model_id, candidate.xy_full_px, camera
        )
        cholesky = np.linalg.cholesky(candidate.covariance_full_px2)
        whitening = np.linalg.solve(cholesky, np.eye(2, dtype=np.float64))
        whitened_residual = whitening @ linearization.residual_full_px
        radius = float(np.linalg.norm(whitened_residual))
        if not math.isfinite(radius):
            raise ValueError("point residual is non-finite")
        weight = 1.0 if radius <= huber_delta else huber_delta / radius
        downweighted += int(weight < 1.0)
        uncalibrated += int(not candidate.covariance_calibrated)
        rows.extend(np.sqrt(weight) * whitening @ linearization.residual_jacobian)
    if not rows:
        return np.empty((0, _STATE_DIMENSION), dtype=np.float64), 0, 0
    result = np.asarray(rows, dtype=np.float64)
    if result.shape != (2 * len(association.matches), _STATE_DIMENSION):
        raise RuntimeError("point information row shape is inconsistent")
    if not np.all(np.isfinite(result)):
        raise ValueError("point information rows are non-finite")
    return result, downweighted, uncalibrated


def _edge_duplicate_key(observation: EdgeObservation) -> tuple[object, ...]:
    body = observation.body_point
    return (
        observation.edge_id,
        body.layer_role.value,
        *body.base_xyz_model.tolist(),
        *observation.observed_full_px.tolist(),
        *observation.normal_full_px.tolist(),
        observation.variance_normal_px2,
    )


def _shared_measurement_timestamp(
        candidates: Sequence[KeypointCandidate],
        edge_observations: Sequence[EdgeObservation],
        ) -> float | None:
    timestamps: list[float] = []
    for candidate in candidates:
        if not isinstance(candidate, KeypointCandidate):
            raise TypeError("every candidate must be a KeypointCandidate")
        timestamps.append(float(candidate.timestamp_s))
    timestamps.extend(float(observation.timestamp_s) for observation in edge_observations)
    if not timestamps:
        return None
    reference = timestamps[0]
    if any(timestamp != reference for timestamp in timestamps[1:]):
        raise ValueError(
            "all point and edge observations must share one measurement timestamp"
        )
    return reference


def _edge_rows(
        state: PoseState,
        observations: Sequence[EdgeObservation],
        camera: CameraModel,
        huber_delta: float,
        ) -> tuple[np.ndarray, np.ndarray, int, int, int, int]:
    """Return exact-refinement rows, grouped evidence rows, and audit counts."""
    raw_rows: list[np.ndarray] = []
    unique_by_group: dict[int, dict[tuple[object, ...], np.ndarray]] = {}
    downweighted = 0
    uncalibrated = 0
    duplicate_count = 0
    for observation in observations:
        linearization = linearize_edge_observation(state, observation, camera)
        inverse_sigma = 1.0 / math.sqrt(observation.variance_normal_px2)
        whitened_residual = linearization.residual_normal_px * inverse_sigma
        radius = abs(float(whitened_residual))
        if not math.isfinite(radius):
            raise ValueError("edge residual is non-finite")
        weight = 1.0 if radius <= huber_delta else huber_delta / radius
        downweighted += int(weight < 1.0)
        uncalibrated += int(not observation.variance_calibrated)
        row = np.sqrt(weight) * inverse_sigma * linearization.residual_jacobian
        if row.shape != (_STATE_DIMENSION,) or not np.all(np.isfinite(row)):
            raise ValueError("edge information row is non-finite")
        raw_rows.append(row)
        group = unique_by_group.setdefault(observation.edge_id, {})
        key = _edge_duplicate_key(observation)
        if key in group:
            duplicate_count += 1
        else:
            group[key] = row

    if raw_rows:
        raw = np.stack(raw_rows)
    else:
        raw = np.empty((0, _STATE_DIMENSION), dtype=np.float64)
    evidence_rows: list[np.ndarray] = []
    correlation_uncalibrated_groups = 0
    for group in unique_by_group.values():
        rows = tuple(group.values())
        count = len(rows)
        if count > 1:
            correlation_uncalibrated_groups += 1
        scale = 1.0 / math.sqrt(count)
        evidence_rows.extend(scale * row for row in rows)
    if evidence_rows:
        evidence = np.stack(evidence_rows)
    else:
        evidence = np.empty((0, _STATE_DIMENSION), dtype=np.float64)
    return (
        raw,
        evidence,
        downweighted,
        uncalibrated,
        duplicate_count,
        correlation_uncalibrated_groups,
    )


def compute_pose_data_information(
        final_state: PoseState,
        candidates: Sequence[KeypointCandidate],
        association: AssociationResult,
        camera: CameraModel,
        *,
        refinement_config: RefinementConfig = RefinementConfig(),
        edge_observations: Sequence[EdgeObservation] = (),
        parameter_scales=None,
        rank_relative_tolerance: float | None = None,
        rank_absolute_tolerance: float = 0.0,
        ) -> PoseDataInformation:
    """Relinearize and summarize current-frame information at ``final_state``.

    The function never reads a tracker, prediction covariance, GT, or a solver
    damping value.  ``association`` is fixed; outliers and missed model points
    do not contribute.  The returned covariance is a local Gauss--Newton/IRLS
    reference for this single association and symmetry mode.
    """
    if not isinstance(final_state, PoseState):
        raise TypeError("final_state must be a PoseState")
    if not isinstance(association, AssociationResult):
        raise TypeError("association must be an AssociationResult")
    if not isinstance(camera, CameraModel):
        raise TypeError("camera must be a CameraModel")
    if not isinstance(refinement_config, RefinementConfig):
        raise TypeError("refinement_config must be a RefinementConfig")
    candidates = tuple(candidates)
    edge_observations = validate_edge_observations(edge_observations)
    measurement_timestamp = _shared_measurement_timestamp(
        candidates, edge_observations
    )
    scales = (refinement_config.parameter_scales if parameter_scales is None
              else np.asarray(parameter_scales, dtype=np.float64).copy())
    if scales.shape != (_STATE_DIMENSION,) or not np.all(np.isfinite(scales)):
        raise ValueError("parameter_scales must be a finite eight-vector")
    if np.any(scales <= 0.0):
        raise ValueError("parameter_scales must be positive")
    absolute_tolerance = float(rank_absolute_tolerance)
    if not math.isfinite(absolute_tolerance) or absolute_tolerance < 0.0:
        raise ValueError("rank_absolute_tolerance must be finite and nonnegative")
    if rank_relative_tolerance is not None:
        relative_tolerance = float(rank_relative_tolerance)
        if not math.isfinite(relative_tolerance) or relative_tolerance <= 0.0:
            raise ValueError("rank_relative_tolerance must be positive and finite")
    else:
        relative_tolerance = None

    point_rows, point_downweighted, uncalibrated_points = _point_rows(
        final_state, candidates, association, camera, refinement_config.huber_delta
    )
    (raw_edge_rows, evidence_edge_rows, edge_downweighted,
     uncalibrated_edges, duplicate_edges,
     correlation_uncalibrated_groups) = _edge_rows(
         final_state, edge_observations, camera, refinement_config.huber_delta
     )
    refinement_rows = np.vstack((point_rows, raw_edge_rows))
    evidence_rows = np.vstack((point_rows, evidence_edge_rows))
    if not np.all(np.isfinite(refinement_rows)) or not np.all(np.isfinite(evidence_rows)):
        raise ValueError("information design contains non-finite values")

    refinement_information = refinement_rows.T @ refinement_rows
    information = evidence_rows.T @ evidence_rows
    scaled_rows = evidence_rows * scales[np.newaxis, :]
    scaled_information = scaled_rows.T @ scaled_rows
    _, singular_values_raw, right_vectors = np.linalg.svd(
        scaled_rows, full_matrices=True
    )
    singular_values = np.zeros(_STATE_DIMENSION, dtype=np.float64)
    singular_values[:len(singular_values_raw)] = singular_values_raw
    largest = float(singular_values[0])
    if relative_tolerance is None:
        relative_tolerance = max(scaled_rows.shape) * np.finfo(np.float64).eps
    rank_tolerance = max(absolute_tolerance, relative_tolerance * largest)
    rank = int(np.count_nonzero(singular_values > rank_tolerance))
    scaled_nullspace = right_vectors[rank:].T.copy()
    physical_nullspace = scales[:, None] * scaled_nullspace
    if physical_nullspace.shape[1]:
        norms = np.linalg.norm(physical_nullspace, axis=0)
        physical_nullspace /= norms[np.newaxis, :]

    if rank == 0:
        observable_condition = None
    else:
        observable_condition = largest / float(singular_values[rank - 1])
        observable_condition = max(1.0, observable_condition)
    if rank == _STATE_DIMENSION:
        jacobian_condition = max(1.0, largest / float(singular_values[-1]))
        information_condition = jacobian_condition * jacobian_condition
        inverse_scaled = (
            right_vectors.T
            @ np.diag(1.0 / np.square(singular_values))
            @ right_vectors
        )
        local_covariance = scales[:, None] * inverse_scaled * scales[None, :]
        local_covariance = 0.5 * (local_covariance + local_covariance.T)
    else:
        jacobian_condition = math.inf
        information_condition = math.inf
        local_covariance = None

    point_count = len(association.matches)
    edge_group_count = len({observation.edge_id for observation in edge_observations})
    variance_inputs_calibrated = (
        uncalibrated_points == 0 and uncalibrated_edges == 0
    )
    if local_covariance is None:
        covariance_label = "UNAVAILABLE_RANK_DEFICIENT"
    elif variance_inputs_calibrated:
        covariance_label = "LOCAL_REFERENCE_CALIBRATED_VARIANCE_INPUTS"
    else:
        covariance_label = "LOCAL_REFERENCE_UNCALIBRATED_VARIANCE_INPUTS"

    return PoseDataInformation(
        information_matrix=information,
        refinement_information_matrix=refinement_information,
        scaled_information_matrix=scaled_information,
        parameter_scales=scales,
        scaled_jacobian_singular_values=singular_values,
        scaled_nullspace_basis=scaled_nullspace,
        physical_nullspace_basis=physical_nullspace,
        rank=rank,
        rank_tolerance=rank_tolerance,
        scaled_jacobian_condition_number=jacobian_condition,
        scaled_information_condition_number=information_condition,
        observable_subspace_condition_number=observable_condition,
        local_covariance=local_covariance,
        variance_inputs_calibrated=variance_inputs_calibrated,
        covariance_calibrated=False,
        covariance_label=covariance_label,
        measurement_timestamp_s=measurement_timestamp,
        matched_point_count=point_count,
        edge_observation_count=len(edge_observations),
        edge_group_count=edge_group_count,
        exact_duplicate_edge_count=duplicate_edges,
        point_huber_downweighted_count=point_downweighted,
        edge_huber_downweighted_count=edge_downweighted,
        uncalibrated_point_covariance_count=uncalibrated_points,
        uncalibrated_edge_variance_count=uncalibrated_edges,
        edge_groups_without_correlation_calibration_count=(
            correlation_uncalibrated_groups
        ),
    )


__all__ = ["PoseDataInformation", "compute_pose_data_information"]
