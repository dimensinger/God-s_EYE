"""One-frame proposal routing with a shared causal work budget.

This is the development entry point for current unordered keypoints. It does
not call tracker.process, manufacture a trusted measurement, or score GT IoU.
The returned reports remain inputs to online evidence assessment/calibration.
"""
from __future__ import annotations
from dataclasses import dataclass
import math
from numbers import Integral
import time

from .directional_start import recover_cold_start
from .recovery import recover_from_association
from .scheduler import BudgetMode, FrameBudget, SchedulerConfig
from .temporal_refine import refine_from_tracker_prior


@dataclass(frozen=True)
class ProposedPoseFrame:
    frame_id: int
    measurement_timestamp_s: float
    route: str
    status: str
    temporal: object | None
    cold: object | None
    recovery: object | None
    budget: FrameBudget
    proposal_elapsed_ms: float
    deadline_exceeded: bool
    requires_cold_next_frame: bool
    reason: str
    tracker_updated: bool = False
    tracker_eligible: bool = False
    confidence: None = None
    gt_metric_status: str = "NOT_EVALUATED_NO_GT"


def propose_pose_frame(candidates, camera, *, frame_id, measurement_timestamp_s,
                       tracker=None, box=None, force_cold=False,
                       facelet_state_id="unknown", native=True,
                       scheduler_config=SchedulerConfig(), clock=time.perf_counter):
    """Route points through temporal refinement, weak recovery, or cold search.

    ``frame_id`` labels a proposal; only tracker.process consumes a frame.
    ``box`` must be a current-image CubeSearchBox. A caller can request cold
    recovery on the next image after ``requires_cold_next_frame`` is returned.
    An unknown/stale prior selects COLD before search begins. Failure of a
    usable prior can promote STRONG to WEAK without resetting its start time
    or the two-refinement allowance. No cold search is started after a weak
    attempt on the same image.

    This first routing entry consumes keypoints only. Image-edge measurements
    remain available through refine_from_tracker_prior's explicit edge API;
    they must not be silently reused across an unrelated cold hypothesis.
    ``budget`` is intentionally returned as the same live object so a later
    evidence assessment remains charged to this frame.
    """
    started = clock()
    if isinstance(frame_id, bool) or not isinstance(frame_id, Integral) or frame_id < 0:
        raise ValueError("frame_id must be a nonnegative integer")
    timestamp = float(measurement_timestamp_s)
    if not math.isfinite(timestamp):
        raise ValueError("finite current measurement timestamp required")
    if not isinstance(facelet_state_id, str) or not facelet_state_id:
        raise ValueError("explicit nonempty facelet_state_id required")
    candidates = tuple(candidates)
    if len({candidate.candidate_id for candidate in candidates}) != len(candidates):
        raise ValueError("unique current candidate IDs required")
    if any(candidate.timestamp_s != timestamp for candidate in candidates):
        raise ValueError("all observations must come from the current measurement time")
    if (sum(candidate.kind.value == "corner" for candidate in candidates) > 24
            or sum(candidate.kind.value == "center" for candidate in candidates) > 16):
        raise ValueError("candidate overflow requires upstream spatial coverage")
    if box is not None and box.timestamp_s != timestamp:
        raise ValueError("box and keypoints must have the same current timestamp")
    prior = (None if tracker is None or force_cold
             else tracker.predict_for_measurement(timestamp))
    mode = BudgetMode.COLD if prior is None else BudgetMode.STRONG
    deadline = (scheduler_config.cold_deadline_ms if prior is None
                else scheduler_config.strong_deadline_ms)
    calls = (scheduler_config.cold_full_calls if prior is None
             else scheduler_config.strong_full_calls)
    budget = FrameBudget(mode, started, deadline, calls,
                         scheduler_config.max_full_refinements, clock=clock)
    budget.record_stage("frame_input_and_prior_ms", started)
    temporal = cold = recovery = None
    route = "COLD" if prior is None else "TEMPORAL"

    def finish(status, reason, requires_cold=False):
        elapsed = budget.elapsed_ms
        return ProposedPoseFrame(int(frame_id), timestamp, route, status, temporal,
            cold, recovery, budget, elapsed, elapsed >= budget.deadline_ms,
            requires_cold, reason)

    if budget.deadline_exceeded:
        return finish("BUDGET_EXHAUSTED", "Input/prior processing exhausted this frame's budget.", prior is None)
    if prior is None:
        cold = recover_cold_start(candidates, camera, budget=budget, box=box,
            facelet_state_id=facelet_state_id, native=native)
        branch = cold.directional if cold.directional is not None else cold.colored
        recovery = branch.recovery
        return finish(cold.status,
            "Cold proposals retain finite-search and identity ambiguity; no tracker measurement was accepted.",
            recovery is None or not recovery.refined)

    temporal = refine_from_tracker_prior(tracker, candidates, camera,
        measurement_timestamp_s=timestamp, budget=budget)
    if temporal.status == "REFINED_CANDIDATE_REQUIRES_ONLINE_GATE":
        return finish(temporal.status,
            "Current temporal candidate is uncalibrated and has not searched competing physical modes.")
    if (temporal.status == "REFINED_CANDIDATE_AFTER_DEADLINE"
            and temporal.data_information is not None
            and temporal.data_information.rank == 8
            and budget.promote_to_weak(scheduler_config)):
        route = "TEMPORAL_WEAK_WINDOW"
        return finish("REFINED_CANDIDATE_WITHIN_WEAK_WINDOW",
            "The strong deadline was missed; the current candidate fits the same frame's weak window. The original temporal deadline flag remains in its source report.")
    # Without a current association there is no bounded matched-quartet weak
    # proposal. Defer global recovery to a separately identified next frame.
    if temporal.association is None:
        return finish(temporal.status, "No current association for weak recovery; request cold on the next frame.", True)
    if not budget.promote_to_weak(scheduler_config):
        return finish(temporal.status, "The same frame has no remaining weak-path allowance.", True)
    route = "TEMPORAL_THEN_WEAK"
    if budget.full_refinements_used >= budget.max_full_refinements:
        return finish("NO_REFINEMENT_BUDGET_FOR_WEAK_RECOVERY",
            "Temporal attempts already spent both full refinements; unused root calls do not permit a new refinement budget.", True)
    recovery = recover_from_association(candidates, temporal.association, camera,
        axis=prior.state.axis, prior=prior.state, budget=budget,
        facelet_state_id=prior.state.facelet_state_id, native=native)
    return finish(recovery.status,
        "Weak recovery shares the original frame clock and reservations; candidates remain unaccepted.",
        not recovery.refined)


def assess_pose_frame_reports(frame, candidates, camera):
    """Assess available sources separately without losing a temporal mode.

    No global winner is invented across temporal and recovery reports. A
    pending-only weak report is still returned alongside temporal diagnostics;
    its competing hypotheses must not disappear merely because it had no time
    for refinement. Both calls consume the same remaining frame time. A
    returned assessment can therefore explicitly report an exhausted budget.
    """
    from .online_acceptance import assess_online_pose_candidate
    sources = []
    if frame.temporal is not None:
        sources.append(("TEMPORAL", frame.temporal))
    if frame.recovery is not None:
        entry = ("RECOVERY", frame.recovery)
        if frame.recovery.refined:
            sources.insert(0, entry)
        else:
            sources.append(entry)
    candidates = tuple(candidates)
    return {name: assess_online_pose_candidate(report, candidates, camera,
        measurement_timestamp_s=frame.measurement_timestamp_s, budget=frame.budget)
        for name, report in sources}
