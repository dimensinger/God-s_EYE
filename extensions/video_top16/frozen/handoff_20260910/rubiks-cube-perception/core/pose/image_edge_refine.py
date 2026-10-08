"""Bounded image-edge refinement of an existing point-only pose candidate.

This is a proposal adapter, not an online acceptance gate. It never receives
ground truth. The original association is frozen, so every retained update is
compared on identical points and identical image-derived edge measurements.
Deadline checks surround bounded atomic operations; NumPy/OpenCV calls cannot
be preempted. An operation that finishes late cannot replace the earlier state.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
import math

import numpy as np

from core.perception.grid_hints import GridHintConfig, generate_grid_line_search_hints
from core.perception.grid_hints_fast_round5 import generate_grid_line_search_hints_fast
from core.perception.local_refine import search_surface_edges, to_pose_edge_observations
from .refinement import RefinementConfig, RefinementResult, RefinementStatus, refine_pose_known_association


@dataclass(frozen=True)
class ImageEdgeRefineConfig:
    max_edges: int = 8
    search_half_width_px: int = 8
    max_joint_steps: int = 2
    max_added_ms: float = 5.0
    minimum_gradient: float = 8.0
    minimum_mask_probability: float = 0.6
    variance_normal_px2: float = 1.0
    experimental_fast_hints: bool = False

    def __post_init__(self):
        if not isinstance(self.experimental_fast_hints, bool):
            raise ValueError("experimental_fast_hints must be an explicit bool")
        GridHintConfig(max_edges=self.max_edges, search_half_width_px=self.search_half_width_px,
                       minimum_mask_probability=self.minimum_mask_probability)
        if isinstance(self.max_joint_steps, bool) or self.max_joint_steps not in (1, 2):
            raise ValueError("max_joint_steps must be 1 or 2")
        for key in ("max_added_ms", "minimum_gradient", "variance_normal_px2"):
            if not math.isfinite(float(getattr(self, key))) or getattr(self, key) <= 0:
                raise ValueError(f"{key} must be finite and positive")


@dataclass(frozen=True)
class ImageEdgeRefineReport:
    selected: RefinementResult
    point_candidate: RefinementResult
    association: object
    status: str
    selected_stage: str
    edge_observations: tuple
    hint_count: int
    joint_steps_attempted: int
    joint_steps_selected: int
    joint_step_timings_ms: tuple
    joint_initial_cost: float | None
    joint_final_cost: float | None
    added_ms: float
    stage_timings_ms: dict
    deadline_exceeded: bool
    added_window_exceeded: bool
    full_refinements_used: int
    late_operation_count: int
    search_rejections: tuple
    selection_reason: str
    requires_online_acceptance: bool = True


def refine_point_candidate_with_image_edges(
        point_candidate, candidates, association, camera, *, budget,
        measurement_timestamp_s, image=None, visible_probability=None,
        image_timestamp_s=None, mask_timestamp_s=None,
        config=ImageEdgeRefineConfig(), refinement_config=RefinementConfig()):
    """Retain the point candidate unless a timely same-objective update improves it.

    The caller has already generated/refined ``point_candidate`` and passes its
    selected association and the ORIGINAL FrameBudget. No reassociation, root
    solve, tracker mutation or GT-dependent hint selection occurs here.
    A missing image or current mask returns the existing point candidate.
    """
    started = budget.clock()
    local_deadline = started + config.max_added_ms / 1000.0
    candidates = tuple(candidates)
    timestamp = float(measurement_timestamp_s)
    if not math.isfinite(timestamp) or any(c.timestamp_s != timestamp for c in candidates):
        raise ValueError("current measurement timestamp required for every candidate")
    if len({c.candidate_id for c in candidates}) != len(candidates):
        raise ValueError("candidate IDs must be unique")
    if (sum(c.kind.value == "corner" for c in candidates) > 24
            or sum(c.kind.value == "center" for c in candidates) > 16):
        raise ValueError("candidate overflow requires upstream spatial coverage")
    selected, edges, hints = point_candidate, (), ()
    attempts = accepted = late = 0
    initial_cost = final_cost = None
    timings, rejections, step_timings = {}, (), []

    def expired():
        return budget.deadline_exceeded or budget.clock() >= local_deadline

    def stage(name, action):
        nonlocal late
        stage_started = budget.clock()
        result = action()
        duration = budget.record_stage("image_edge_" + name, stage_started)
        timings[name] = timings.get(name, 0.0) + duration
        if name == "joint_ms":
            step_timings.append(duration)
        if expired():
            late += 1
        return result

    def report(status, reason):
        now = budget.clock()
        return ImageEdgeRefineReport(
            selected, point_candidate, association, status,
            "image_edges" if accepted else "points", edges, len(hints),
            attempts, accepted, tuple(step_timings), initial_cost, final_cost,
            max(0.0, (now - started) * 1000.0), timings,
            budget.deadline_exceeded, now >= local_deadline,
            budget.full_refinements_used, late, rejections, reason)

    if expired():
        return report("BUDGET_EXHAUSTED", "No new operation started after the shared deadline.")
    if image is None or visible_probability is None:
        return report("POINT_ONLY_MISSING_IMAGE_OR_MASK", "Retained the existing point-only candidate.")
    if image_timestamp_s != timestamp or mask_timestamp_s != timestamp:
        raise ValueError("image and predicted mask must explicitly identify the current measurement timestamp")
    if (not isinstance(image, np.ndarray) or image.dtype != np.uint8
            or image.ndim != 3 or image.shape[2] != 3):
        raise ValueError("original BGR uint8 image required")
    mask = np.asarray(visible_probability)
    if mask.shape != image.shape[:2] or mask.dtype != np.float32:
        raise ValueError("current float32 visible probability must match original image dimensions")
    if len(association.matches) < 4:
        return report("POINT_ONLY_INSUFFICIENT_MATCHES", "At least four current point matches are required.")
    if point_candidate.status in (RefinementStatus.BUDGET_EXHAUSTED,
            RefinementStatus.INSUFFICIENT_MATCHES, RefinementStatus.INVALID_INITIAL_STATE,
            RefinementStatus.NUMERICAL_FAILURE):
        return report("POINT_ONLY_INVALID_CANDIDATE", "No valid point refinement is available.")
    if budget.full_refinements_used >= budget.max_full_refinements:
        return report("BUDGET_EXHAUSTED", "Shared refinement allowance is already consumed.")
    hint_generator = generate_grid_line_search_hints_fast if config.experimental_fast_hints else generate_grid_line_search_hints
    hint_result = stage("hints_ms", lambda: hint_generator(
        point_candidate.state, camera, mask, GridHintConfig(
            max_edges=config.max_edges, search_half_width_px=config.search_half_width_px,
            minimum_mask_probability=config.minimum_mask_probability)))
    hints = hint_result.hints
    if expired():
        return report("BUDGET_EXHAUSTED", "Hint generation consumed the remaining window.")
    if not hints:
        return report("POINT_ONLY_NO_EDGES", hint_result.status)
    search = stage("search_ms", lambda: search_surface_edges(
        image, hints, visible_probability=mask, timestamp_s=timestamp,
        search_half_width=config.search_half_width_px,
        minimum_gradient=config.minimum_gradient,
        minimum_mask_probability=config.minimum_mask_probability,
        variance_reference_px2=config.variance_normal_px2))
    rejections = tuple(search["diagnostics"])
    if expired():
        return report("BUDGET_EXHAUSTED", "Edge search consumed the remaining window.")
    edges = stage("bridge_ms", lambda: to_pose_edge_observations(search))
    if expired():
        return report("BUDGET_EXHAUSTED", "Edge conversion consumed the remaining window.")
    if not edges:
        return report("POINT_ONLY_NO_EDGES", "No unambiguous image edge measurement.")
    if not budget.reserve_full_refinement():
        return report("BUDGET_EXHAUSTED", "Shared refinement reservation refused.")
    # One shared full-refinement reservation. Each continuation is a bounded
    # one-step atomic LM call and is checked against the same deadline.
    atomic_config = replace(refinement_config, max_iterations=1,
                            max_edge_joint_iterations=1, max_damping_retries=1)
    state = point_candidate.state
    for _ in range(config.max_joint_steps):
        if expired():
            break
        attempts += 1
        trial = stage("joint_ms", lambda: refine_pose_known_association(
            state, candidates, association, camera, config=atomic_config,
            budget=None, edge_observations=edges))
        if initial_cost is None and math.isfinite(trial.initial_robust_cost):
            initial_cost = final_cost = trial.initial_robust_cost
        if expired():
            break
        if (trial.status in (RefinementStatus.NUMERICAL_FAILURE, RefinementStatus.INVALID_INITIAL_STATE)
                or not math.isfinite(trial.final_robust_cost)):
            break
        if trial.final_robust_cost >= trial.initial_robust_cost:
            break
        if final_cost is not None and trial.final_robust_cost >= final_cost:
            break
        selected, state = trial, trial.state
        final_cost = trial.final_robust_cost
        accepted += 1
    if expired():
        return report("BUDGET_EXHAUSTED", "Kept only improvements completed before both deadlines.")
    return report("IMAGE_EDGE_CANDIDATE" if accepted else "POINT_ONLY_NO_IMPROVEMENT",
                  "Fixed points/association/edges; joint objective decreased." if accepted
                  else "Joint objective did not improve; retained the point candidate.")
