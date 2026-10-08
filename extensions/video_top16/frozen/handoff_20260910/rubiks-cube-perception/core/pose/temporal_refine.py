"""Current-observation refinement from a read-only causal tracker prior.

The result is an uncalibrated proposal. No confidence score is invented and no
tracker measurement is inserted: acceptance belongs to the calibrated gate.
"""
from __future__ import annotations
from dataclasses import dataclass
import math
import numpy as np
from .association import AssociationConfig, associate_keypoints
from .edge_observations import validate_edge_observations
from .refinement import (
    RefinementConfig, RefinementStatus, linearize_observation,
    project_state, visible_model_keypoint_ids, refine_pose_with_single_reassociation,
)
from .observations import ModelProjection
from .uncertainty import compute_pose_data_information


@dataclass(frozen=True)
class TemporalRefinementReport:
    status: str
    prior: object | None
    association: object | None
    refinement: object | None
    data_information: object | None
    full_calls_used: int
    full_refinements_used: int
    deadline_exceeded: bool
    tracker_updated: bool = False
    confidence: None = None
    reason: str = ""


def refine_from_tracker_prior(tracker, candidates, camera, *, measurement_timestamp_s, budget,
                               edge_observations=(), association_config=AssociationConfig(),
                               refinement_config=RefinementConfig()):
    """Propose a strong-frame update; all work shares the supplied frame budget.

    Prediction covariance is used only for correspondence gating. The refiner
    and final data-information matrix use current measured variances alone.
    The caller may route a failed proposal to weak recovery with this same
    budget; it must not reset the two-refinement/four-root frame allowance.
    """
    timestamp = float(measurement_timestamp_s)
    if not math.isfinite(timestamp):
        raise ValueError("finite measurement timestamp required")
    candidates = tuple(candidates)
    edges = validate_edge_observations(edge_observations)
    if len({c.candidate_id for c in candidates}) != len(candidates):
        raise ValueError("unique candidate IDs required")
    if (sum(c.kind.value == "corner" for c in candidates) > 24
            or sum(c.kind.value == "center" for c in candidates) > 16):
        raise ValueError("candidate overflow requires upstream spatial coverage")
    if any(c.timestamp_s != timestamp for c in candidates) or any(e.timestamp_s != timestamp for e in edges):
        raise ValueError("points and edges must come from the current measurement time")
    prior = association = refinement = information = None

    def result(status, reason):
        return TemporalRefinementReport(status, prior, association, refinement, information,
            budget.full_calls_used, budget.full_refinements_used, budget.deadline_exceeded, reason=reason)

    if budget.deadline_exceeded:
        return result("BUDGET_EXHAUSTED", "No new measurement was inserted into the tracker.")
    started = budget.clock()
    prior = tracker.predict_for_measurement(timestamp)
    if prior is None:
        budget.record_stage("temporal_prior_ms", started)
        return result("NEEDS_COLD_RECOVERY", "No usable current-time causal prior.")
    budget.record_stage("temporal_prior_ms", started)
    started = budget.clock()
    try:
        ids = visible_model_keypoint_ids(prior.state)
        projections = project_state(prior.state, camera, ids)
        with_uncertainty = []
        for projection in projections:
            if budget.deadline_exceeded:
                return result("BUDGET_EXHAUSTED", "Projection uncertainty exceeded the shared soft deadline.")
            jacobian = linearize_observation(prior.state, projection.model_id, projection.xy_full_px, camera).residual_jacobian
            projected_covariance = jacobian @ prior.covariance @ jacobian.T
            projected_covariance = .5*(projected_covariance+projected_covariance.T)
            with_uncertainty.append(ModelProjection(projection.model_id, projection.xy_full_px,
                visible=True, prediction_covariance_px2=projected_covariance))
        association = associate_keypoints(candidates, with_uncertainty, association_config)
    except (ValueError, np.linalg.LinAlgError, FloatingPointError) as error:
        return result("NEEDS_WEAK_RECOVERY", f"Numerical projection/association failure: {type(error).__name__}: {error}")
    finally:
        budget.record_stage("temporal_projection_association_ms", started)
    if len(association.matches) < 4:
        return result("NEEDS_WEAK_RECOVERY", "Too few current matched observations to refine the prior.")
    started = budget.clock()
    refinement = refine_pose_with_single_reassociation(prior.state, candidates, association, camera,
        budget=budget, visible_model_ids=ids, edge_observations=edges,
        refinement_config=refinement_config, association_config=association_config)
    budget.record_stage("temporal_refinement_ms", started)
    selected = refinement.selected
    if selected.status in (RefinementStatus.BUDGET_EXHAUSTED, RefinementStatus.INSUFFICIENT_MATCHES,
                           RefinementStatus.INVALID_INITIAL_STATE, RefinementStatus.NUMERICAL_FAILURE):
        return result("NEEDS_WEAK_RECOVERY", selected.status.value)
    if budget.deadline_exceeded:
        return result("UNASSESSED_REFINED_CANDIDATE", "The shared deadline left no time for final data information.")
    selected_association = refinement.reassociated if refinement.selected_stage == "second" else refinement.initial_association
    started = budget.clock()
    try:
        information = compute_pose_data_information(selected.state, candidates, selected_association, camera,
            edge_observations=edges, refinement_config=refinement_config)
    except (ValueError, np.linalg.LinAlgError, FloatingPointError) as error:
        return result("UNASSESSED_REFINED_CANDIDATE", f"Numerical data-information failure: {type(error).__name__}: {error}")
    finally:
        budget.record_stage("temporal_data_information_ms", started)
    if budget.deadline_exceeded:
        return result("REFINED_CANDIDATE_AFTER_DEADLINE", "Final data information completed after the shared soft deadline; no tracker measurement was accepted.")
    return result("QUOTIENT_ONLY" if information.rank < 8 else "REFINED_CANDIDATE_REQUIRES_ONLINE_GATE",
        "Data information is local and uncalibrated; current evidence must pass identity/ambiguity and trust checks before tracker.process receives a measurement.")
