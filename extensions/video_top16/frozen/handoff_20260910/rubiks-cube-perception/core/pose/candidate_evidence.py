"""Bounded, uncalibrated evidence summaries for recovery candidates.

This module does not accept a tracker state.  It only organizes the current
``RecoveryReport`` output, including candidates which did not receive a full
refinement.  Its numerical duplicate thresholds are bookkeeping tolerances;
they are not a calibrated symmetry quotient or a probability of correctness.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
import math

import numpy as np

from .association import AssociationResult
from .hypotheses import PoseState
from .recovery import RecoveryCandidate, RecoveryReport
from .refinement import RefinementResult, RefinementStatus, ReassociationRefinementResult


MAX_INPUT_CANDIDATES = 64


@dataclass(frozen=True)
class NumericDuplicateThresholds:
    """Strict numerical tolerances used only to collapse solver duplicates."""

    rotation_rad: float = 1e-6
    translation_model_units: float = 1e-6
    layer_angle_rad: float = 1e-6
    interpretation: str = "UNCALIBRATED_NUMERIC_DUPLICATE_ONLY"

    def __post_init__(self):
        for name in ("rotation_rad", "translation_model_units", "layer_angle_rad"):
            value = float(getattr(self, name))
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be positive and finite")
            object.__setattr__(self, name, value)
        if self.interpretation != "UNCALIBRATED_NUMERIC_DUPLICATE_ONLY":
            raise ValueError("duplicate thresholds cannot be presented as calibrated")


@dataclass(frozen=True)
class ResidualEvidence:
    """Named residual sources; association pixels are not final-state reprojections."""

    matched_observation_count: int
    outlier_observation_count: int
    missed_model_count: int
    residual_source: str
    association_snapshot_pixel_residual_rms_px: float | None
    association_snapshot_pixel_residual_median_px: float | None
    association_snapshot_pixel_residual_max_px: float | None
    association_snapshot_mahalanobis_radius_rms: float | None
    association_snapshot_mahalanobis_radius_median: float | None
    association_snapshot_mahalanobis_radius_max: float | None
    final_whitened_point_count: int
    final_whitened_point_rms: float | None
    final_whitened_point_median: float | None
    final_whitened_point_p95: float | None
    final_whitened_point_max: float | None
    final_whitened_edge_count: int
    final_whitened_edge_rms: float | None
    final_whitened_edge_median: float | None
    final_whitened_edge_p95: float | None
    final_whitened_edge_max: float | None


@dataclass(frozen=True, eq=False)
class CandidateEvidence:
    rank: int
    representative: RecoveryCandidate
    state: PoseState
    source_stage: str
    source_stages: tuple[str, ...]
    best_full_observation_cost: float
    representative_full_observation_cost: float
    selectable_refined: bool
    refined_member_count: int
    pending_member_count: int
    numeric_duplicates_collapsed: int
    support_count: int
    assignment: tuple[tuple[int, int], ...]
    visible_model_ids: tuple[int, ...]
    facelet_state_id: str
    physical_identity_status: str
    normal_rank: int | None
    observability_status: str
    residuals: ResidualEvidence


@dataclass(frozen=True, eq=False)
class CandidateEvidenceReport:
    status: str
    upstream_recovery_status: str
    upstream_reason: str
    hypotheses: tuple[CandidateEvidence, ...]
    selected: CandidateEvidence | None
    best: CandidateEvidence | None
    runner_up: CandidateEvidence | None
    best_full_observation_cost: float | None
    runner_up_full_observation_cost: float | None
    non_equivalent_score_gap: float | None
    non_equivalent_hypothesis_count: int
    input_refined_count: int
    input_pending_count: int
    unprocessed_pending_count: int
    numeric_duplicates_collapsed: int
    summary_omitted_count: int
    deadline_exceeded: bool
    search_truncated: bool
    finite_search_completeness: str
    excludes_unseen_solutions: bool
    truncation_reasons: tuple[str, ...]
    unknown_facelet_state_count: int
    thresholds: NumericDuplicateThresholds
    score_interpretation: str
    tracker_acceptance: str
    reason: str


@dataclass(frozen=True)
class _RawEvidence:
    candidate: RecoveryCandidate
    stage: str
    state: PoseState
    score: float
    assignment: tuple[tuple[int, int], ...]
    visible_model_ids: tuple[int, ...]
    normal_rank: int | None
    residuals: ResidualEvidence


def _stats(values, *, include_p95=False):
    try:
        values = np.asarray(tuple(values), dtype=np.float64)
    except (TypeError, ValueError) as error:
        raise ValueError("residual diagnostics must be a finite numeric sequence") from error
    if values.size == 0:
        return (0, None, None, None, None) if include_p95 else (None, None, None)
    if values.ndim != 1 or not np.all(np.isfinite(values)) or np.any(values < 0):
        raise ValueError("residual diagnostics must be finite and nonnegative")
    rms = float(np.sqrt(np.mean(values*values)))
    median = float(np.median(values))
    maximum = float(np.max(values))
    if include_p95:
        return len(values), rms, median, float(np.quantile(values, .95)), maximum
    return rms, median, maximum


def _residual_evidence(candidate, refinement):
    association = candidate.association
    pixel = [math.hypot(*match.residual_full_px) for match in association.matches]
    mahalanobis = [math.sqrt(match.mahalanobis_sq) for match in association.matches]
    pixel_rms, pixel_median, pixel_max = _stats(pixel)
    maha_rms, maha_median, maha_max = _stats(mahalanobis)
    point = () if refinement is None else refinement.final_whitened_radii
    edge = () if refinement is None else refinement.final_edge_whitened_absolute_residuals
    point_count, point_rms, point_median, point_p95, point_max = _stats(point, include_p95=True)
    edge_count, edge_rms, edge_median, edge_p95, edge_max = _stats(edge, include_p95=True)
    return ResidualEvidence(
        len(association.matches), len(association.outlier_candidate_ids),
        len(association.missed_model_ids),
        ("ASSOCIATION_SNAPSHOT_AT_UNREFINED_SEED" if refinement is None
         else "ASSOCIATION_SNAPSHOT_BEFORE_SELECTED_REFINEMENT"),
        pixel_rms, pixel_median, pixel_max,
        maha_rms, maha_median, maha_max, point_count, point_rms, point_median,
        point_p95, point_max, edge_count, edge_rms, edge_median, edge_p95,
        edge_max,
    )


def _validate_candidate(candidate, stage):
    if not isinstance(candidate, RecoveryCandidate):
        raise ValueError("recovery entries must be RecoveryCandidate instances")
    score = float(candidate.score)
    if not math.isfinite(score):
        raise ValueError("candidate full-observation cost must be finite")
    if not isinstance(candidate.association, AssociationResult):
        raise ValueError("candidate association must be an AssociationResult")
    if stage == "REFINED":
        if not isinstance(candidate.refinement, ReassociationRefinementResult):
            raise ValueError("refined evidence needs a refinement result")
        refinement = candidate.refinement.selected
        if not isinstance(refinement, RefinementResult):
            raise ValueError("refined evidence needs a selected RefinementResult")
        invalid = {
            RefinementStatus.BUDGET_EXHAUSTED,
            RefinementStatus.INSUFFICIENT_MATCHES,
            RefinementStatus.INVALID_INITIAL_STATE,
            RefinementStatus.NUMERICAL_FAILURE,
        }
        try:
            status = RefinementStatus(refinement.status)
        except (TypeError, ValueError) as error:
            raise ValueError("unknown refinement status") from error
        if status in invalid:
            raise ValueError("refined evidence has an unusable refinement status")
        rank = refinement.normal_rank
        if isinstance(rank, bool) or not isinstance(rank, (int, np.integer)) or not 0 <= rank <= 8:
            raise ValueError("normal_rank must be an integer in [0,8]")
        rank = int(rank)
    else:
        if candidate.refinement is not None:
            raise ValueError("pending evidence cannot contain a completed refinement")
        refinement, rank = None, None
    try:
        state = candidate.state
    except (AttributeError, TypeError, ValueError) as error:
        raise ValueError("candidate state is unavailable") from error
    if not isinstance(state, PoseState) or state.translation[2] <= 0:
        raise ValueError("candidate needs a usable positive-depth PoseState")
    assignment = tuple(sorted((match.candidate_id, match.model_id)
                              for match in candidate.association.matches))
    visible = tuple(sorted({match.model_id for match in candidate.association.matches}
                           | set(candidate.association.missed_model_ids)))
    residuals = _residual_evidence(candidate, refinement)
    return _RawEvidence(candidate, stage, state, score, assignment, visible, rank, residuals)


def _rotation_distance(first, second):
    cosine = (float(np.trace(first @ second.T))-1.0)/2.0
    return math.acos(float(np.clip(cosine, -1.0, 1.0)))


def _numerically_equivalent(first, second, thresholds):
    # Physical state and visible/correspondence identities are part of the
    # equivalence key.  This intentionally does not implement a cube symmetry
    # quotient, since doing so without state remapping could erase real modes.
    if (first.state.facelet_state_id != second.state.facelet_state_id
            or first.state.axis != second.state.axis
            or first.visible_model_ids != second.visible_model_ids
            or first.assignment != second.assignment):
        return False
    return (
        _rotation_distance(first.state.rotation, second.state.rotation)
        <= thresholds.rotation_rad
        and np.linalg.norm(first.state.translation-second.state.translation)
        <= thresholds.translation_model_units
        and np.linalg.norm(first.state.theta_rad-second.state.theta_rad)
        <= thresholds.layer_angle_rad
    )


def _raw_sort_key(item):
    state = item.state
    return (
        item.score, 0 if item.stage == "REFINED" else 1,
        state.facelet_state_id, state.axis, item.visible_model_ids,
        item.assignment, tuple(state.rotation.reshape(-1)),
        tuple(state.translation), tuple(state.theta_rad),
    )


def _make_evidence(group):
    ordered = sorted(group, key=_raw_sort_key)
    refined = [item for item in ordered if item.stage == "REFINED"]
    representative = refined[0] if refined else ordered[0]
    stages = tuple(stage for stage in ("REFINED", "PENDING")
                   if any(item.stage == stage for item in ordered))
    state = representative.state
    rank = representative.normal_rank
    if rank is None:
        observability = "NOT_REFINED_OBSERVABILITY_UNKNOWN"
    elif rank < 8:
        observability = "QUOTIENT_ONLY_NORMAL_RANK_LT_8"
    else:
        observability = "FULL_NORMAL_RANK_DIAGNOSTIC_ONLY"
    identity = ("PHYSICAL_IDENTITY_UNVERIFIED_UNKNOWN_FACELET_STATE"
                if state.facelet_state_id == "unknown"
                else "SUPPLIED_FACELET_STATE_ID_NOT_ACCEPTED")
    return CandidateEvidence(
        rank=0,
        representative=representative.candidate,
        state=state,
        source_stage=representative.stage,
        source_stages=stages,
        best_full_observation_cost=min(item.score for item in ordered),
        representative_full_observation_cost=representative.score,
        selectable_refined=bool(refined),
        refined_member_count=len(refined),
        pending_member_count=len(ordered)-len(refined),
        numeric_duplicates_collapsed=len(ordered)-1,
        support_count=representative.residuals.matched_observation_count,
        assignment=representative.assignment,
        visible_model_ids=representative.visible_model_ids,
        facelet_state_id=state.facelet_state_id,
        physical_identity_status=identity,
        normal_rank=rank,
        observability_status=observability,
        residuals=representative.residuals,
    )


def _validate_report(report):
    if not isinstance(report, RecoveryReport):
        raise ValueError("a RecoveryReport is required")
    try:
        refined, pending = tuple(report.refined), tuple(report.pending)
    except TypeError as error:
        raise ValueError("refined and pending evidence must be finite collections") from error
    if len(refined)+len(pending) > MAX_INPUT_CANDIDATES:
        raise ValueError(f"evidence input exceeds the fixed cap of {MAX_INPUT_CANDIDATES}")
    if len({id(candidate) for candidate in refined+pending}) != len(refined)+len(pending):
        raise ValueError("one recovery candidate appears in both evidence collections")
    for name in ("quartets_tested", "physical_seed_count", "quotient_only_count",
                 "algebraic_failures", "full_calls_used", "full_refinements_used"):
        value = getattr(report, name)
        if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value < 0:
            raise ValueError(f"{name} must be a nonnegative integer")
    if not isinstance(report.deadline_exceeded, (bool, np.bool_)):
        raise ValueError("deadline_exceeded must be boolean")
    if not isinstance(report.status, str) or not report.status:
        raise ValueError("recovery status must be a nonempty string")
    if not isinstance(report.reason, str):
        raise ValueError("recovery reason must be a string")
    timings_valid = isinstance(report.stage_timings_ms, dict)
    if timings_valid:
        try:
            timings_valid = all(
                isinstance(name, str) and math.isfinite(float(value)) and float(value) >= 0
                for name, value in report.stage_timings_ms.items()
            )
        except (TypeError, ValueError):
            timings_valid = False
    if not timings_valid:
        raise ValueError("stage timings must be finite nonnegative values")
    return refined, pending


def summarize_candidate_evidence(report, *, max_hypotheses=4,
                                 thresholds=NumericDuplicateThresholds()):
    """Summarize bounded recovery evidence without accepting a pose.

    The returned hypotheses are ordered by current full-observation cost.  If
    a lower-cost pending mode exists it stays ahead of the best refined mode;
    ``selected`` nevertheless refers only to a usable refined candidate.  A
    single returned hypothesis never establishes that unseen solutions were
    excluded by the upstream finite search.
    """
    if (isinstance(max_hypotheses, bool) or not isinstance(max_hypotheses, int)
            or not 2 <= max_hypotheses <= 8):
        raise ValueError("max_hypotheses must be an integer within 2..8")
    if not isinstance(thresholds, NumericDuplicateThresholds):
        raise ValueError("thresholds must be NumericDuplicateThresholds")
    refined, pending = _validate_report(report)
    raw = ([_validate_candidate(candidate, "REFINED") for candidate in refined]
           + [_validate_candidate(candidate, "PENDING") for candidate in pending])
    raw.sort(key=_raw_sort_key)
    groups = []
    for item in raw:
        group = next((group for group in groups
                      if _numerically_equivalent(item, group[0], thresholds)), None)
        if group is None:
            groups.append([item])
        else:
            group.append(item)
    evidence = [_make_evidence(group) for group in groups]
    evidence.sort(key=lambda item: (
        item.best_full_observation_cost, 0 if item.selectable_refined else 1,
        item.facelet_state_id, item.state.axis, item.visible_model_ids,
        item.assignment, tuple(item.state.rotation.reshape(-1)),
        tuple(item.state.translation), tuple(item.state.theta_rad),
    ))
    evidence = [replace(item, rank=index+1) for index, item in enumerate(evidence)]
    best = evidence[0] if evidence else None
    runner_up = evidence[1] if len(evidence) > 1 else None
    selected = next((item for item in evidence if item.selectable_refined), None)

    retained = list(evidence[:max_hypotheses])
    if selected is not None and all(item is not selected for item in retained):
        retained[-1] = selected
        retained.sort(key=lambda item: item.rank)
    omitted = len(evidence)-len(retained)
    pending_count = len(pending)
    deadline = bool(report.deadline_exceeded)
    search_truncated = deadline or report.status == "BUDGET_EXHAUSTED"
    truncation = []
    if deadline:
        truncation.append("SHARED_DEADLINE_EXCEEDED")
    elif report.status == "BUDGET_EXHAUSTED":
        truncation.append("UPSTREAM_BUDGET_STATUS")
    if pending_count:
        truncation.append("UNREFINED_PENDING_CANDIDATES")
    if omitted:
        truncation.append("SUMMARY_HYPOTHESIS_CAP")

    if (selected is None and not evidence
            and (report.status == "QUOTIENT_ONLY" or report.quotient_only_count > 0)):
        status = "QUOTIENT_ONLY"
        reason = "Only quotient evidence was returned; no fully observable refined PoseState is selectable."
    elif selected is None:
        status = "NO_REFINED_CANDIDATE"
        reason = "No usable refined state is selectable; pending evidence remains diagnostic only."
    elif selected.normal_rank is not None and selected.normal_rank < 8:
        status = "QUOTIENT_ONLY"
        reason = "The selected refined diagnostic has normal rank below eight; full pose observability is not established."
    elif len(evidence) > 1:
        status = "AMBIGUOUS_DIAGNOSTIC"
        reason = "Multiple non-equivalent current-frame modes remain; their score gap is uncalibrated."
    else:
        status = "UNCALIBRATED_CANDIDATE"
        reason = "One refined mode is summarized, but bounded search does not exclude unseen solutions."

    gap = None if runner_up is None else (
        runner_up.best_full_observation_cost-best.best_full_observation_cost
    )
    return CandidateEvidenceReport(
        status=status,
        upstream_recovery_status=report.status,
        upstream_reason=report.reason,
        hypotheses=tuple(retained),
        selected=selected,
        best=best,
        runner_up=runner_up,
        best_full_observation_cost=(
            None if best is None else best.best_full_observation_cost
        ),
        runner_up_full_observation_cost=(
            None if runner_up is None else runner_up.best_full_observation_cost
        ),
        non_equivalent_score_gap=gap,
        non_equivalent_hypothesis_count=len(evidence),
        input_refined_count=len(refined),
        input_pending_count=pending_count,
        unprocessed_pending_count=pending_count,
        numeric_duplicates_collapsed=len(raw)-len(evidence),
        summary_omitted_count=omitted,
        deadline_exceeded=deadline,
        search_truncated=search_truncated,
        finite_search_completeness="NOT_ESTABLISHED_BY_BOUNDED_RECOVERY",
        excludes_unseen_solutions=False,
        truncation_reasons=tuple(truncation),
        unknown_facelet_state_count=sum(
            item.facelet_state_id == "unknown" for item in evidence
        ),
        thresholds=thresholds,
        score_interpretation="UNCALIBRATED_FULL_OBSERVATION_COST_DIFFERENCE",
        tracker_acceptance="NOT_PERFORMED",
        reason=reason,
    )
