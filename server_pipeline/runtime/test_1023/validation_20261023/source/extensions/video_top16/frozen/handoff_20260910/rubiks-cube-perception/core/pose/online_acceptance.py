"""Current-frame pose features for later online-gate calibration.

This module deliberately stops before tracker acceptance.  It binds a selected
refined state to the current candidates, selected association, camera, and edge
observations; recomputes final residual and data-only information features; and
records deterministic fingerprints for replay.  No ground truth is read, no
probability is invented, and no ``PoseMeasurement`` is produced.

The upstream temporal and recovery reports do not retain an input fingerprint.
Their stored final whitened residuals are therefore rechecked against the
supplied observations, but that consistency check is not a cryptographic proof
of source provenance.  The returned fingerprint describes this recomputation.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from enum import Enum
import hashlib
import json
import math
from typing import Any, Sequence

import numpy as np

from .association import AssociationResult
from .candidate_evidence import summarize_candidate_evidence
from .edge_observations import (
    EdgeObservation,
    validate_edge_observations,
)
from .hypotheses import PoseState
from .observations import KeypointCandidate, KeypointKind, model_kind
from .recovery import RecoveryReport
from .refinement import (
    CameraModel,
    RefinementConfig,
    RefinementResult,
    RefinementStatus,
    ReassociationRefinementResult,
    linearize_edge_observation,
    linearize_observation,
)
from .scheduler import FrameBudget
from .temporal_refine import TemporalRefinementReport
from .uncertainty import PoseDataInformation, compute_pose_data_information


MAX_CORNER_CANDIDATES = 24
MAX_CENTER_CANDIDATES = 16
FINGERPRINT_SCHEMA = "pose-online-features-input-v1"
GT_METRIC_STATUS = "NOT_EVALUATED_NO_GT"
IDENTITY_LINEAGE_STATUS = "NOT_VERIFIED"
CALIBRATION_STATUS = "NO_CALIBRATED_ONLINE_ACCEPTANCE_POLICY"
SOURCE_INPUT_BINDING_STATUS = (
    "SOURCE_REPORT_HAS_NO_INPUT_FINGERPRINT_RESIDUALS_RECHECKED"
)


class OnlineAssessmentStatus(str, Enum):
    FEATURES_READY_UNCALIBRATED = "FEATURES_READY_UNCALIBRATED"
    FEATURES_READY_RANK_DEFICIENT = "FEATURES_READY_RANK_DEFICIENT"
    NO_REFINED_SELECTION = "NO_REFINED_SELECTION"
    INPUT_INVALID = "INPUT_INVALID"
    SOURCE_INPUT_MISMATCH = "SOURCE_INPUT_MISMATCH"
    UPSTREAM_DEADLINE_EXCEEDED = "UPSTREAM_DEADLINE_EXCEEDED"
    BUDGET_EXHAUSTED_BEFORE_INFORMATION = (
        "BUDGET_EXHAUSTED_BEFORE_INFORMATION"
    )
    INFORMATION_FAILED = "INFORMATION_FAILED"
    COMPLETED_AFTER_DEADLINE = "COMPLETED_AFTER_DEADLINE"


@dataclass(frozen=True)
class NumericSummary:
    count: int
    rms: float | None
    median: float | None
    p95: float | None
    maximum: float | None


@dataclass(frozen=True)
class FinalResidualFeatures:
    pixel_norms_px: tuple[float, ...]
    point_whitened_radii: tuple[float, ...]
    edge_whitened_absolute_residuals: tuple[float, ...]
    pixel: NumericSummary
    point_whitened: NumericSummary
    edge_whitened: NumericSummary


@dataclass(frozen=True)
class ObservationSupportFeatures:
    candidate_count: int
    corner_candidate_count: int
    center_candidate_count: int
    matched_observation_count: int
    outlier_observation_count: int
    missed_model_count: int
    matched_candidate_ids: tuple[int, ...]
    matched_model_ids: tuple[int, ...]
    outlier_candidate_ids: tuple[int, ...]
    missed_model_ids: tuple[int, ...]


@dataclass(frozen=True)
class ModeEvidenceFeatures:
    status: str
    competing_modes_searched: bool
    non_equivalent_hypothesis_count: int | None
    non_equivalent_score_gap: float | None
    pending_hypothesis_count: int | None
    summary_omitted_count: int | None
    search_truncated: bool
    finite_search_completeness: str
    unknown_facelet_state_count: int | None


@dataclass(frozen=True)
class AcceptanceFingerprints:
    schema: str
    candidates_sha256: str | None
    camera_sha256: str | None
    edges_sha256: str | None
    input_bundle_sha256: str | None
    state_sha256: str | None
    association_sha256: str | None
    combined_sha256: str | None


@dataclass(frozen=True, eq=False)
class OnlineAcceptanceAssessment:
    status: OnlineAssessmentStatus
    source_kind: str
    source_status: str
    measurement_timestamp_s: float | None
    selected_state: PoseState | None
    selected_association: AssociationResult | None
    selected_facelet_state_id: str | None
    physical_identity_status: str
    identity_lineage_status: str
    source_input_binding_status: str
    support: ObservationSupportFeatures
    modes: ModeEvidenceFeatures
    residuals: FinalResidualFeatures | None
    data_information: PoseDataInformation | None
    fingerprints: AcceptanceFingerprints
    information_complete: bool
    variance_inputs_calibrated: bool | None
    covariance_calibrated: bool
    uncalibrated_point_covariance_count: int | None
    uncalibrated_edge_variance_count: int | None
    edge_groups_without_correlation_calibration_count: int | None
    tracker_eligible: bool
    confidence: None
    calibration_status: str
    gt_metric_status: str
    uses_ground_truth: bool
    upstream_report_deadline_exceeded: bool
    deadline_exceeded: bool
    stage_elapsed_ms: float
    reason_codes: tuple[str, ...]

    def __post_init__(self) -> None:
        object.__setattr__(self, "status", OnlineAssessmentStatus(self.status))
        if self.tracker_eligible:
            raise ValueError("this development feature report cannot accept a tracker")
        if self.confidence is not None:
            raise ValueError("uncalibrated online features cannot contain confidence")
        if self.calibration_status != CALIBRATION_STATUS:
            raise ValueError("no calibrated online-acceptance policy is available")
        if self.gt_metric_status != GT_METRIC_STATUS or self.uses_ground_truth:
            raise ValueError("online features cannot claim a GT metric result")
        if self.identity_lineage_status != IDENTITY_LINEAGE_STATUS:
            raise ValueError("physical identity lineage is not verified here")
        if self.information_complete != (self.data_information is not None):
            raise ValueError("information_complete disagrees with data_information")
        if self.data_information is None:
            if self.variance_inputs_calibrated is not None:
                raise ValueError("incomplete information cannot claim variance calibration")
            if self.covariance_calibrated:
                raise ValueError("incomplete information cannot claim covariance calibration")
        else:
            if self.variance_inputs_calibrated != self.data_information.variance_inputs_calibrated:
                raise ValueError("variance calibration flag disagrees with information")
            if self.covariance_calibrated != self.data_information.covariance_calibrated:
                raise ValueError("covariance calibration flag disagrees with information")
        if not math.isfinite(float(self.stage_elapsed_ms)) or self.stage_elapsed_ms < 0.0:
            raise ValueError("stage_elapsed_ms must be finite and nonnegative")

    @property
    def data_rank(self) -> int | None:
        return None if self.data_information is None else self.data_information.rank

    @property
    def data_nullity(self) -> int | None:
        return None if self.data_information is None else self.data_information.nullity

    @property
    def scaled_jacobian_condition_number(self) -> float | None:
        return (
            None
            if self.data_information is None
            else self.data_information.scaled_jacobian_condition_number
        )

    @property
    def observable_subspace_condition_number(self) -> float | None:
        return (
            None
            if self.data_information is None
            else self.data_information.observable_subspace_condition_number
        )

    @property
    def physical_nullspace_basis(self) -> np.ndarray | None:
        return (
            None
            if self.data_information is None
            else self.data_information.physical_nullspace_basis
        )


@dataclass(frozen=True)
class _Selection:
    source_kind: str
    source_status: str
    state: PoseState | None
    association: AssociationResult | None
    refinement: RefinementResult | None
    modes: ModeEvidenceFeatures
    physical_identity_status: str
    upstream_deadline_exceeded: bool
    error: str | None = None


_EMPTY_SUPPORT = ObservationSupportFeatures(
    candidate_count=0,
    corner_candidate_count=0,
    center_candidate_count=0,
    matched_observation_count=0,
    outlier_observation_count=0,
    missed_model_count=0,
    matched_candidate_ids=(),
    matched_model_ids=(),
    outlier_candidate_ids=(),
    missed_model_ids=(),
)

_EMPTY_FINGERPRINTS = AcceptanceFingerprints(
    schema=FINGERPRINT_SCHEMA,
    candidates_sha256=None,
    camera_sha256=None,
    edges_sha256=None,
    input_bundle_sha256=None,
    state_sha256=None,
    association_sha256=None,
    combined_sha256=None,
)

_NO_MODE_EVIDENCE = ModeEvidenceFeatures(
    status="SOURCE_REPORT_NOT_VALIDATED",
    competing_modes_searched=False,
    non_equivalent_hypothesis_count=None,
    non_equivalent_score_gap=None,
    pending_hypothesis_count=None,
    summary_omitted_count=None,
    search_truncated=False,
    finite_search_completeness="NOT_AVAILABLE",
    unknown_facelet_state_count=None,
)

_USABLE_REFINEMENT_STATUSES = {
    RefinementStatus.CONVERGED,
    RefinementStatus.MAX_ITERATIONS,
    RefinementStatus.NO_ACCEPTED_STEP,
}


def _summary(values: Sequence[float]) -> NumericSummary:
    array = np.asarray(tuple(values), dtype=np.float64)
    if array.size == 0:
        return NumericSummary(0, None, None, None, None)
    if array.ndim != 1 or not np.all(np.isfinite(array)) or np.any(array < 0.0):
        raise ValueError("residual diagnostics must be finite and nonnegative")
    return NumericSummary(
        count=int(array.size),
        rms=float(np.sqrt(np.mean(np.square(array)))),
        median=float(np.median(array)),
        p95=float(np.quantile(array, 0.95)),
        maximum=float(np.max(array)),
    )


def _sha256(payload: Any) -> str:
    encoded = json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        allow_nan=False,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _candidate_payload(candidate: KeypointCandidate) -> dict[str, Any]:
    return {
        "candidate_id": candidate.candidate_id,
        "xy_full_px": candidate.xy_full_px.tolist(),
        "covariance_full_px2": candidate.covariance_full_px2.tolist(),
        "kind": candidate.kind.value,
        "kind_probability": candidate.kind_probability.tolist(),
        "identity_probability": candidate.identity_probability.tolist(),
        "detector_confidence": candidate.detector_confidence,
        "source": candidate.source,
        "duplicate_group_id": candidate.duplicate_group_id,
        "timestamp_s": candidate.timestamp_s,
        "covariance_calibrated": candidate.covariance_calibrated,
        "hard_identity": candidate.hard_identity,
    }


def _camera_payload(camera: CameraModel) -> dict[str, Any]:
    return {
        "intrinsic_matrix": camera.intrinsic_matrix.tolist(),
        "distortion_coefficients": camera.distortion_coefficients.tolist(),
    }


def _edge_payload(observation: EdgeObservation) -> dict[str, Any]:
    return {
        "observation_id": observation.observation_id,
        "edge_id": observation.edge_id,
        "sample_index": observation.sample_index,
        "base_xyz_model": observation.body_point.base_xyz_model.tolist(),
        "layer_role": observation.body_point.layer_role.value,
        "observed_full_px": observation.observed_full_px.tolist(),
        "normal_full_px": observation.normal_full_px.tolist(),
        "variance_normal_px2": observation.variance_normal_px2,
        "detector_confidence": observation.detector_confidence,
        "source": observation.source,
        "timestamp_s": observation.timestamp_s,
        "variance_calibrated": observation.variance_calibrated,
    }


def _state_payload(state: PoseState) -> dict[str, Any]:
    return {
        "rotation": state.rotation.tolist(),
        "translation": state.translation.tolist(),
        "theta_rad": state.theta_rad.tolist(),
        "axis": state.axis,
        "facelet_state_id": state.facelet_state_id,
    }


def _association_payload(association: AssociationResult) -> dict[str, Any]:
    return {
        "matches": [
            {
                "candidate_id": match.candidate_id,
                "model_id": match.model_id,
                "duplicate_group_id": match.duplicate_group_id,
                "mahalanobis_sq": match.mahalanobis_sq,
                "residual_full_px": list(match.residual_full_px),
                "edge_cost": match.edge_cost,
            }
            for match in sorted(
                association.matches,
                key=lambda item: (item.candidate_id, item.model_id),
            )
        ],
        "outlier_candidate_ids": sorted(association.outlier_candidate_ids),
        "missed_model_ids": sorted(association.missed_model_ids),
        "total_cost": association.total_cost,
        "feasible_edge_count": association.feasible_edge_count,
        "gated_edge_count": association.gated_edge_count,
    }


def _fingerprints(
    candidates: Sequence[KeypointCandidate],
    camera: CameraModel,
    edges: Sequence[EdgeObservation],
    timestamp: float,
    state: PoseState | None,
    association: AssociationResult | None,
) -> AcceptanceFingerprints:
    candidate_payload = [
        _candidate_payload(item)
        for item in sorted(candidates, key=lambda value: value.candidate_id)
    ]
    camera_payload = _camera_payload(camera)
    edge_payload = [
        _edge_payload(item)
        for item in sorted(edges, key=lambda value: value.observation_id)
    ]
    candidate_hash = _sha256(candidate_payload)
    camera_hash = _sha256(camera_payload)
    edge_hash = _sha256(edge_payload)
    input_hash = _sha256({
        "schema": FINGERPRINT_SCHEMA,
        "measurement_timestamp_s": timestamp,
        "candidates": candidate_payload,
        "camera": camera_payload,
        "edges": edge_payload,
    })
    state_hash = None if state is None else _sha256(_state_payload(state))
    association_hash = (
        None if association is None else _sha256(_association_payload(association))
    )
    combined_hash = None
    if state_hash is not None and association_hash is not None:
        combined_hash = _sha256({
            "schema": FINGERPRINT_SCHEMA,
            "input_bundle_sha256": input_hash,
            "state_sha256": state_hash,
            "association_sha256": association_hash,
        })
    return AcceptanceFingerprints(
        schema=FINGERPRINT_SCHEMA,
        candidates_sha256=candidate_hash,
        camera_sha256=camera_hash,
        edges_sha256=edge_hash,
        input_bundle_sha256=input_hash,
        state_sha256=state_hash,
        association_sha256=association_hash,
        combined_sha256=combined_hash,
    )


def _selected_association(
    refinement: ReassociationRefinementResult,
) -> AssociationResult:
    if not isinstance(refinement, ReassociationRefinementResult):
        raise ValueError("selected refinement must be a reassociation result")
    if refinement.selected_stage == "first":
        association = refinement.initial_association
        if refinement.selected is not refinement.first:
            raise ValueError("selected first refinement does not match selected_stage")
    elif refinement.selected_stage == "second":
        association = refinement.reassociated
        if refinement.second is None or refinement.selected is not refinement.second:
            raise ValueError("selected second refinement does not match selected_stage")
        if association is None:
            raise ValueError("selected second refinement has no reassociation")
    else:
        raise ValueError("selected_stage must be first or second")
    if not isinstance(association, AssociationResult):
        raise ValueError("selected association must be an AssociationResult")
    return association


def _temporal_selection(report: TemporalRefinementReport) -> _Selection:
    mode = ModeEvidenceFeatures(
        status="COMPETING_MODES_NOT_SEARCHED",
        competing_modes_searched=False,
        non_equivalent_hypothesis_count=None,
        non_equivalent_score_gap=None,
        pending_hypothesis_count=None,
        summary_omitted_count=None,
        search_truncated=False,
        finite_search_completeness="NOT_SEARCHED_TEMPORAL_LOCAL_MODE",
        unknown_facelet_state_count=None,
    )
    source_status = str(report.status)
    refinement = report.refinement
    if not isinstance(refinement, ReassociationRefinementResult):
        return _Selection(
            "TEMPORAL", source_status, None, None, None, mode,
            "NO_SELECTED_PHYSICAL_STATE", bool(report.deadline_exceeded),
            "NO_REFINED_SELECTION",
        )
    selected = refinement.selected
    if (
        not isinstance(selected, RefinementResult)
        or RefinementStatus(selected.status) not in _USABLE_REFINEMENT_STATUSES
    ):
        return _Selection(
            "TEMPORAL", source_status, None, None, None, mode,
            "NO_USABLE_REFINED_PHYSICAL_STATE", bool(report.deadline_exceeded),
            "NO_USABLE_REFINED_SELECTION",
        )
    try:
        association = _selected_association(refinement)
    except (TypeError, ValueError) as error:
        return _Selection(
            "TEMPORAL", source_status, selected.state, None, selected, mode,
            "SUPPLIED_FACELET_STATE_ID_NOT_ACCEPTED",
            bool(report.deadline_exceeded), f"INVALID_SELECTED_ASSOCIATION:{error}",
        )
    state = selected.state
    mode = replace(
        mode,
        unknown_facelet_state_count=int(state.facelet_state_id == "unknown"),
    )
    identity = (
        "PHYSICAL_IDENTITY_UNVERIFIED_UNKNOWN_FACELET_STATE"
        if state.facelet_state_id == "unknown"
        else "SUPPLIED_FACELET_STATE_ID_NOT_ACCEPTED"
    )
    return _Selection(
        "TEMPORAL", source_status, state, association, selected, mode,
        identity, bool(report.deadline_exceeded),
    )


def _recovery_selection(report: RecoveryReport) -> _Selection:
    evidence = summarize_candidate_evidence(report)
    selected_evidence = evidence.selected
    if evidence.non_equivalent_hypothesis_count > 1:
        mode_status = "MULTIPLE_NON_EQUIVALENT_MODES_RETAINED"
    elif evidence.non_equivalent_hypothesis_count == 1:
        mode_status = "SINGLE_RETAINED_MODE_SEARCH_INCOMPLETE"
    else:
        mode_status = "NO_RETAINED_PHYSICAL_MODE"
    modes = ModeEvidenceFeatures(
        status=mode_status,
        competing_modes_searched=True,
        non_equivalent_hypothesis_count=evidence.non_equivalent_hypothesis_count,
        non_equivalent_score_gap=evidence.non_equivalent_score_gap,
        pending_hypothesis_count=evidence.unprocessed_pending_count,
        summary_omitted_count=evidence.summary_omitted_count,
        search_truncated=evidence.search_truncated,
        finite_search_completeness=evidence.finite_search_completeness,
        unknown_facelet_state_count=evidence.unknown_facelet_state_count,
    )
    if selected_evidence is None:
        return _Selection(
            "RECOVERY", str(report.status), None, None, None, modes,
            "NO_SELECTED_PHYSICAL_STATE", bool(report.deadline_exceeded),
            "NO_REFINED_SELECTION",
        )
    candidate = selected_evidence.representative
    refinement = candidate.refinement
    if not isinstance(refinement, ReassociationRefinementResult):
        return _Selection(
            "RECOVERY", str(report.status), selected_evidence.state, None, None,
            modes, selected_evidence.physical_identity_status,
            bool(report.deadline_exceeded), "SELECTED_EVIDENCE_HAS_NO_REFINEMENT",
        )
    selected = refinement.selected
    try:
        association = _selected_association(refinement)
    except (TypeError, ValueError) as error:
        return _Selection(
            "RECOVERY", str(report.status), selected_evidence.state, None,
            selected, modes, selected_evidence.physical_identity_status,
            bool(report.deadline_exceeded), f"INVALID_SELECTED_ASSOCIATION:{error}",
        )
    if candidate.association != association:
        return _Selection(
            "RECOVERY", str(report.status), selected_evidence.state, association,
            selected, modes, selected_evidence.physical_identity_status,
            bool(report.deadline_exceeded),
            "RECOVERY_CANDIDATE_ASSOCIATION_IS_NOT_SELECTED_ASSOCIATION",
        )
    return _Selection(
        "RECOVERY", str(report.status), selected_evidence.state, association,
        selected, modes, selected_evidence.physical_identity_status,
        bool(report.deadline_exceeded),
    )


def _extract_selection(
    report: TemporalRefinementReport | RecoveryReport,
) -> _Selection:
    if isinstance(report, TemporalRefinementReport):
        return _temporal_selection(report)
    if isinstance(report, RecoveryReport):
        return _recovery_selection(report)
    raise TypeError("source_report must be TemporalRefinementReport or RecoveryReport")


def _validate_inputs(
    candidates: Sequence[KeypointCandidate],
    camera: CameraModel,
    edges: Sequence[EdgeObservation],
    timestamp: float,
) -> None:
    if not isinstance(camera, CameraModel):
        raise TypeError("camera must be a CameraModel")
    if not math.isfinite(timestamp):
        raise ValueError("measurement_timestamp_s must be finite")
    if any(not isinstance(candidate, KeypointCandidate) for candidate in candidates):
        raise TypeError("every candidate must be a KeypointCandidate")
    candidate_ids = [candidate.candidate_id for candidate in candidates]
    if len(candidate_ids) != len(set(candidate_ids)):
        raise ValueError("candidate IDs must be unique")
    corner_count = sum(candidate.kind is KeypointKind.CORNER for candidate in candidates)
    center_count = len(candidates) - corner_count
    if corner_count > MAX_CORNER_CANDIDATES or center_count > MAX_CENTER_CANDIDATES:
        raise ValueError("candidate overflow exceeds 24 corners or 16 centers")
    if any(candidate.timestamp_s != timestamp for candidate in candidates):
        raise ValueError("all candidates must use the measurement timestamp")
    if any(edge.timestamp_s != timestamp for edge in edges):
        raise ValueError("all edge observations must use the measurement timestamp")


def _validate_association(
    candidates: Sequence[KeypointCandidate], association: AssociationResult
) -> None:
    if not isinstance(association, AssociationResult):
        raise TypeError("selected association must be an AssociationResult")
    by_id = {candidate.candidate_id: candidate for candidate in candidates}
    matched_ids = set()
    for match in association.matches:
        candidate = by_id.get(match.candidate_id)
        if candidate is None:
            raise ValueError(
                f"association references missing candidate {match.candidate_id}"
            )
        if candidate.kind is not model_kind(match.model_id):
            raise ValueError("association contains a cross-kind match")
        if candidate.hard_identity is not None and candidate.hard_identity != match.model_id:
            raise ValueError("association violates a hard identity")
        if candidate.duplicate_group_id != match.duplicate_group_id:
            raise ValueError("association duplicate-group ID disagrees with candidate")
        matched_ids.add(match.candidate_id)
    outlier_ids = set(association.outlier_candidate_ids)
    if not outlier_ids.issubset(by_id):
        raise ValueError("association outliers reference missing candidates")
    if matched_ids | outlier_ids != set(by_id):
        raise ValueError("association does not partition every current candidate")
    for model_id in association.missed_model_ids:
        try:
            model_kind(model_id)
        except (TypeError, IndexError) as error:
            raise ValueError(
                f"association references invalid missed model {model_id!r}"
            ) from error


def _support(
    candidates: Sequence[KeypointCandidate],
    association: AssociationResult | None,
) -> ObservationSupportFeatures:
    corner_count = sum(candidate.kind is KeypointKind.CORNER for candidate in candidates)
    if association is None:
        return ObservationSupportFeatures(
            len(candidates), corner_count, len(candidates) - corner_count,
            0, 0, 0, (), (), (), (),
        )
    return ObservationSupportFeatures(
        candidate_count=len(candidates),
        corner_candidate_count=corner_count,
        center_candidate_count=len(candidates) - corner_count,
        matched_observation_count=len(association.matches),
        outlier_observation_count=len(association.outlier_candidate_ids),
        missed_model_count=len(association.missed_model_ids),
        matched_candidate_ids=tuple(match.candidate_id for match in association.matches),
        matched_model_ids=tuple(match.model_id for match in association.matches),
        outlier_candidate_ids=tuple(association.outlier_candidate_ids),
        missed_model_ids=tuple(association.missed_model_ids),
    )


def _residual_features(
    state: PoseState,
    candidates: Sequence[KeypointCandidate],
    association: AssociationResult,
    camera: CameraModel,
    edges: Sequence[EdgeObservation],
) -> FinalResidualFeatures:
    by_id = {candidate.candidate_id: candidate for candidate in candidates}
    pixel_norms = []
    whitened = []
    for match in association.matches:
        candidate = by_id[match.candidate_id]
        linearization = linearize_observation(
            state, match.model_id, candidate.xy_full_px, camera
        )
        residual = linearization.residual_full_px
        pixel_norms.append(float(np.linalg.norm(residual)))
        cholesky = np.linalg.cholesky(candidate.covariance_full_px2)
        whitened.append(float(np.linalg.norm(np.linalg.solve(cholesky, residual))))
    edge_whitened = []
    for observation in edges:
        linearization = linearize_edge_observation(state, observation, camera)
        edge_whitened.append(
            abs(float(linearization.residual_normal_px))
            / math.sqrt(observation.variance_normal_px2)
        )
    pixel_tuple = tuple(pixel_norms)
    whitened_tuple = tuple(whitened)
    edge_tuple = tuple(edge_whitened)
    return FinalResidualFeatures(
        pixel_norms_px=pixel_tuple,
        point_whitened_radii=whitened_tuple,
        edge_whitened_absolute_residuals=edge_tuple,
        pixel=_summary(pixel_tuple),
        point_whitened=_summary(whitened_tuple),
        edge_whitened=_summary(edge_tuple),
    )


def _source_residuals_match(
    refinement: RefinementResult,
    residuals: FinalResidualFeatures,
) -> bool:
    expected_points = np.asarray(
        refinement.final_whitened_radii, dtype=np.float64
    )
    actual_points = np.asarray(residuals.point_whitened_radii, dtype=np.float64)
    expected_edges = np.asarray(
        refinement.final_edge_whitened_absolute_residuals, dtype=np.float64
    )
    actual_edges = np.asarray(
        residuals.edge_whitened_absolute_residuals, dtype=np.float64
    )
    return (
        expected_points.shape == actual_points.shape
        and expected_edges.shape == actual_edges.shape
        and np.allclose(expected_points, actual_points, rtol=1e-10, atol=1e-12)
        and np.allclose(expected_edges, actual_edges, rtol=1e-10, atol=1e-12)
        and refinement.edge_observation_count == len(actual_edges)
    )


def assess_online_pose_candidate(
    source_report: TemporalRefinementReport | RecoveryReport,
    candidates: Sequence[KeypointCandidate],
    camera: CameraModel,
    *,
    edge_observations: Sequence[EdgeObservation] = (),
    measurement_timestamp_s: float,
    budget: FrameBudget,
    refinement_config: RefinementConfig = RefinementConfig(),
) -> OnlineAcceptanceAssessment:
    """Recompute current-data features without making an acceptance decision."""
    if not isinstance(budget, FrameBudget):
        raise TypeError("budget must be the live FrameBudget for this frame")
    started = budget.clock()
    source_kind = type(source_report).__name__
    source_status = str(getattr(source_report, "status", "UNKNOWN"))
    modes = _NO_MODE_EVIDENCE
    state = None
    association = None
    refinement = None
    physical_identity_status = "NO_SELECTED_PHYSICAL_STATE"
    candidates_tuple: tuple[KeypointCandidate, ...] = ()
    edges: tuple[EdgeObservation, ...] = ()
    support = _EMPTY_SUPPORT
    fingerprints = _EMPTY_FINGERPRINTS
    residuals = None
    information = None
    timestamp: float | None = None
    upstream_deadline_exceeded = False

    def finish(
        status: OnlineAssessmentStatus,
        *reason_codes: str,
        binding_status: str = "NOT_AVAILABLE_NO_REFINED_SELECTION",
    ) -> OnlineAcceptanceAssessment:
        elapsed = budget.record_stage("online_acceptance_features_ms", started)
        final_status = status
        deadline = bool(budget.deadline_exceeded)
        if (
            information is not None
            and deadline
            and status in {
                OnlineAssessmentStatus.FEATURES_READY_UNCALIBRATED,
                OnlineAssessmentStatus.FEATURES_READY_RANK_DEFICIENT,
            }
        ):
            final_status = OnlineAssessmentStatus.COMPLETED_AFTER_DEADLINE
            reason_codes = (*reason_codes, "SHARED_FRAME_DEADLINE_EXCEEDED")
        return OnlineAcceptanceAssessment(
            status=final_status,
            source_kind=source_kind,
            source_status=source_status,
            measurement_timestamp_s=timestamp,
            selected_state=state,
            selected_association=association,
            selected_facelet_state_id=(None if state is None else state.facelet_state_id),
            physical_identity_status=physical_identity_status,
            identity_lineage_status=IDENTITY_LINEAGE_STATUS,
            source_input_binding_status=binding_status,
            support=support,
            modes=modes,
            residuals=residuals,
            data_information=information,
            fingerprints=fingerprints,
            information_complete=information is not None,
            variance_inputs_calibrated=(
                None if information is None else information.variance_inputs_calibrated
            ),
            covariance_calibrated=(
                False if information is None else information.covariance_calibrated
            ),
            uncalibrated_point_covariance_count=(
                None
                if information is None
                else information.uncalibrated_point_covariance_count
            ),
            uncalibrated_edge_variance_count=(
                None
                if information is None
                else information.uncalibrated_edge_variance_count
            ),
            edge_groups_without_correlation_calibration_count=(
                None
                if information is None
                else information.edge_groups_without_correlation_calibration_count
            ),
            tracker_eligible=False,
            confidence=None,
            calibration_status=CALIBRATION_STATUS,
            gt_metric_status=GT_METRIC_STATUS,
            uses_ground_truth=False,
            upstream_report_deadline_exceeded=upstream_deadline_exceeded,
            deadline_exceeded=deadline,
            stage_elapsed_ms=elapsed,
            reason_codes=tuple(reason_codes),
        )

    try:
        timestamp = float(measurement_timestamp_s)
        candidates_tuple = tuple(candidates)
        edges = validate_edge_observations(edge_observations)
        _validate_inputs(candidates_tuple, camera, edges, timestamp)
        selection = _extract_selection(source_report)
        source_kind = selection.source_kind
        source_status = selection.source_status
        modes = selection.modes
        state = selection.state
        association = selection.association
        refinement = selection.refinement
        physical_identity_status = selection.physical_identity_status
        upstream_deadline_exceeded = selection.upstream_deadline_exceeded
        support = _support(candidates_tuple, association)
        fingerprints = _fingerprints(
            candidates_tuple, camera, edges, timestamp, state, association
        )
    except (TypeError, ValueError, OverflowError) as error:
        if timestamp is not None and not math.isfinite(timestamp):
            timestamp = None
        return finish(
            OnlineAssessmentStatus.INPUT_INVALID,
            f"INPUT_VALIDATION_FAILED:{type(error).__name__}:{error}",
        )

    if selection.error is not None:
        return finish(
            OnlineAssessmentStatus.NO_REFINED_SELECTION,
            selection.error,
        )
    assert state is not None and association is not None and refinement is not None
    try:
        _validate_association(candidates_tuple, association)
        support = _support(candidates_tuple, association)
    except (TypeError, ValueError) as error:
        return finish(
            OnlineAssessmentStatus.INPUT_INVALID,
            f"SELECTED_ASSOCIATION_INVALID:{type(error).__name__}:{error}",
        )

    upstream_deadline_accommodated = (
        selection.upstream_deadline_exceeded
        and budget.mode.value == "WEAK"
        and not budget.deadline_exceeded
    )
    if selection.upstream_deadline_exceeded and not upstream_deadline_accommodated:
        return finish(
            OnlineAssessmentStatus.UPSTREAM_DEADLINE_EXCEEDED,
            "UPSTREAM_REPORT_COMPLETED_AFTER_SHARED_DEADLINE",
        )
    if budget.deadline_exceeded:
        return finish(
            OnlineAssessmentStatus.BUDGET_EXHAUSTED_BEFORE_INFORMATION,
            "SHARED_FRAME_BUDGET_EXHAUSTED_BEFORE_INFORMATION",
        )

    try:
        residuals = _residual_features(
            state, candidates_tuple, association, camera, edges
        )
    except (ValueError, np.linalg.LinAlgError, FloatingPointError) as error:
        return finish(
            OnlineAssessmentStatus.INFORMATION_FAILED,
            f"FINAL_RESIDUAL_RECOMPUTATION_FAILED:{type(error).__name__}:{error}",
        )
    if not _source_residuals_match(refinement, residuals):
        return finish(
            OnlineAssessmentStatus.SOURCE_INPUT_MISMATCH,
            "SOURCE_FINAL_RESIDUALS_DO_NOT_MATCH_CURRENT_INPUTS",
            binding_status="SOURCE_REPORT_HAS_NO_INPUT_FINGERPRINT_RESIDUAL_MISMATCH",
        )
    if budget.deadline_exceeded:
        return finish(
            OnlineAssessmentStatus.BUDGET_EXHAUSTED_BEFORE_INFORMATION,
            "SHARED_FRAME_BUDGET_EXHAUSTED_BEFORE_INFORMATION",
            binding_status=SOURCE_INPUT_BINDING_STATUS,
        )

    try:
        information = compute_pose_data_information(
            state,
            candidates_tuple,
            association,
            camera,
            refinement_config=refinement_config,
            edge_observations=edges,
        )
    except (ValueError, np.linalg.LinAlgError, FloatingPointError) as error:
        return finish(
            OnlineAssessmentStatus.INFORMATION_FAILED,
            f"DATA_INFORMATION_RECOMPUTATION_FAILED:{type(error).__name__}:{error}",
            binding_status=SOURCE_INPUT_BINDING_STATUS,
        )

    reasons = [
        CALIBRATION_STATUS,
        "PHYSICAL_IDENTITY_LINEAGE_NOT_VERIFIED",
    ]
    if upstream_deadline_accommodated:
        reasons.append(
            "UPSTREAM_STRONG_DEADLINE_EXCEEDED_WITHIN_CURRENT_WEAK_BUDGET"
        )
    if modes.status == "COMPETING_MODES_NOT_SEARCHED":
        reasons.append("COMPETING_MODES_NOT_SEARCHED")
    if modes.non_equivalent_hypothesis_count is not None and (
        modes.non_equivalent_hypothesis_count > 1
    ):
        reasons.append("MULTIPLE_NON_EQUIVALENT_MODES_RETAINED")
    if modes.pending_hypothesis_count:
        reasons.append("UNREFINED_PENDING_MODES_RETAINED")
    if modes.search_truncated:
        reasons.append("MODE_SEARCH_TRUNCATED")
    if state.facelet_state_id == "unknown":
        reasons.append("UNKNOWN_FACELET_STATE_ID")
    if information.rank < 8:
        reasons.append("CURRENT_DATA_RANK_DEFICIENT")
        status = OnlineAssessmentStatus.FEATURES_READY_RANK_DEFICIENT
    else:
        status = OnlineAssessmentStatus.FEATURES_READY_UNCALIBRATED
    if not information.variance_inputs_calibrated:
        reasons.append("MEASUREMENT_VARIANCE_INPUTS_UNCALIBRATED")
    if not information.covariance_calibrated:
        reasons.append("STATE_COVARIANCE_NOT_CALIBRATED")
    return finish(status, *reasons, binding_status=SOURCE_INPUT_BINDING_STATUS)


__all__ = [
    "AcceptanceFingerprints",
    "FinalResidualFeatures",
    "ModeEvidenceFeatures",
    "NumericSummary",
    "ObservationSupportFeatures",
    "OnlineAcceptanceAssessment",
    "OnlineAssessmentStatus",
    "assess_online_pose_candidate",
]
