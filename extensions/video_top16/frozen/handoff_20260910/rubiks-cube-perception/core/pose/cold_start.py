"""Bounded cold-start branch when three current centers have color evidence.

No center color or physical identity is inferred from candidate array order.
The less-than-three-center directional initializer remains an explicit missing
branch; this module never substitutes a successful-looking default pose.
"""
from __future__ import annotations
from dataclasses import dataclass
from itertools import zip_longest
import math
import numpy as np
from .association import AssociationConfig, associate_keypoints
from .proposals import propose_three_center_poses, propose_sparse_quartets
from .recovery import recover_from_quartets
from .refinement import project_state, visible_model_keypoint_ids
from .hypotheses import PoseState


@dataclass(frozen=True)
class ColdStartConfig:
    max_coarse_states: int = 96
    max_center_pose_modes: int = 8
    max_retained_coarse_states: int = 4
    max_quartets: int = 128
    beam_width: int = 64
    coarse_stage_ms: float = 40.0
    prediction_sigma_reference_px: float = 12.0

    def __post_init__(self):
        for name, limit in (("max_coarse_states", 200), ("max_retained_coarse_states", 8),
                            ("max_quartets", 128), ("beam_width", 64), ("max_center_pose_modes", 8)):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or not 1 <= value <= limit:
                raise ValueError(f"{name} must be within 1..{limit}")
        if (not math.isfinite(self.coarse_stage_ms) or self.coarse_stage_ms <= 0
                or not math.isfinite(self.prediction_sigma_reference_px) or self.prediction_sigma_reference_px <= 0):
            raise ValueError("positive finite coarse-stage time and reference covariance required")


@dataclass(frozen=True)
class ColdStartReport:
    status: str
    center_report: object
    coarse_states_scored: int
    retained_coarse_states: int
    coarse_stage_limit_reached: bool
    proposals: tuple
    recovery: object | None
    reason: str
    center_pose_modes_considered: int = 0
    dropped_center_pose_modes: int = 0
    coarse_states_attempted: int = 0
    coarse_theta_pairs_deg: tuple = ()
    retained_mode_indices: tuple = ()
    eligible_grid_states: int = 0
    grid_states_pruned: int = 0


def _retain_diverse_grid(rows, maximum):
    """Rows: score, ordinal, state, projections, metadata, mode index.

    Reserve mode representatives first, then mode/axis representatives, then
    other angle states. More than ``maximum`` plausible modes can still lose
    coverage; this only prevents one direction's angles monopolizing the pool.
    """
    ordered = sorted(rows, key=lambda row: (row[0], row[1]))
    selected, used, modes, mode_axes = [], set(), set(), set()
    for pass_index in range(3):
        for row in ordered:
            if row[1] in used:
                continue
            mode, mode_axis = row[5], (row[5], row[2].axis)
            if pass_index == 0 and mode in modes:
                continue
            if pass_index == 1 and mode_axis in mode_axes:
                continue
            selected.append(row)
            used.add(row[1])
            modes.add(mode)
            mode_axes.add(mode_axis)
            if len(selected) >= maximum:
                return selected
    return selected


def _select_center_modes(proposals, maximum):
    # Keep a representative of each center-assignment branch before its other
    # AP3P roots. This is bounded mode selection, not a completeness guarantee.
    groups = {}
    for proposal in proposals:
        groups.setdefault(proposal.center_pairs, []).append(proposal)
    groups = sorted(groups.values(), key=lambda items: (items[0].identity_nll, items[0].center_pairs))
    selected = []
    for row in zip_longest(*groups):
        for proposal in row:
            if proposal is None:
                continue
            if any(np.linalg.norm(proposal.rotation-old.rotation) < 1e-8
                   and np.linalg.norm(proposal.translation-old.translation) < 1e-8
                   and proposal.center_pairs == old.center_pairs for old in selected):
                continue
            selected.append(proposal)
            if len(selected) == maximum:
                return selected
    return selected


def _diverse_coarse_states(modes, axes, facelet_state_id, budget):
    axes = tuple(axes)
    if not axes or len(set(axes)) != len(axes) or any(axis not in ("x", "y", "z") for axis in axes):
        raise ValueError("one to three distinct axes required")
    first = [(0, 0), (-45, -45), (45, 45), (-45, 45), (45, -45),
             (0, -45), (-45, 0), (0, 45), (45, 0)]
    grid = first+[(a, b) for a in (0, -22.5, 22.5, -45, 45)
                 for b in (0, -22.5, 22.5, -45, 45) if (a, b) not in first]
    # Offset modes through the angle grid: early termination cannot spend all
    # slots on zero angles merely because many AP3P modes were returned.
    for round_index in range(len(grid)*len(axes)):
        for mode_index, mode in enumerate(modes):
            if budget.deadline_exceeded:
                return
            theta = grid[(round_index//len(axes)+mode_index) % len(grid)]
            axis = axes[(round_index+mode_index) % len(axes)]
            yield mode_index, PoseState(mode.rotation, mode.translation, np.radians(theta), axis, facelet_state_id)


def recover_from_colored_centers(candidates, camera, *, budget, axes=("x", "y", "z"),
                                 facelet_state_id="unknown", config=ColdStartConfig(), native=True):
    candidates = tuple(candidates)
    if (sum(c.kind.value == "corner" for c in candidates) > 24
            or sum(c.kind.value == "center" for c in candidates) > 16):
        raise ValueError("candidate overflow requires upstream spatial coverage; no silent truncation")
    start = budget.clock()
    centers = propose_three_center_poses(candidates, camera, budget=budget)
    budget.record_stage("center_identity_ap3p_ms", start)
    if not centers.proposals:
        return ColdStartReport("BUDGET_EXHAUSTED" if budget.deadline_exceeded else "NEEDS_DIRECTIONAL_OR_TEMPORAL_INITIALIZER",
            centers, 0, 0, False, (), None, centers.reason or "No current colored-center pose proposal")
    start = budget.clock()
    coarse_deadline = start+config.coarse_stage_ms/1000
    covariance = np.eye(2)*config.prediction_sigma_reference_px**2
    coarse_config = AssociationConfig(mahalanobis_gate_sq=36.0)
    modes = _select_center_modes(centers.proposals, config.max_center_pose_modes)
    eligible, scored, attempted, limit_reached, angles_seen = [], 0, 0, False, set()
    for center_index, state in _diverse_coarse_states(modes, axes, facelet_state_id, budget):
        if budget.deadline_exceeded or budget.clock() >= coarse_deadline or attempted >= config.max_coarse_states:
            limit_reached = True
            break
        attempted += 1
        angles_seen.add(tuple(float(value) for value in np.degrees(state.theta_rad)))
        try:
            projections = project_state(state, camera, visible_model_keypoint_ids(state), prediction_covariance_px2=covariance)
            assignment = associate_keypoints(candidates, projections, coarse_config)
        except (ValueError, np.linalg.LinAlgError):
            continue
        scored += 1
        if sum(m.model_id >= 6 for m in assignment.matches) < 4:
            continue
        score = assignment.total_cost+modes[center_index].identity_nll
        eligible.append((score, scored, state, projections, modes[center_index], center_index))
    retained = _retain_diverse_grid(eligible, config.max_retained_coarse_states)
    budget.record_stage("cold_projection_only_grid_ms", start)
    start = budget.clock()
    per_state = []
    for _, _, state, projections, center_proposal, _ in retained:
        if budget.deadline_exceeded:
            break
        sparse = propose_sparse_quartets(candidates, projections, camera, axis=state.axis, budget=budget,
            center_pairs=center_proposal.center_pairs, beam_width=config.beam_width, association_config=coarse_config)
        per_state.append(sparse.proposals)
    proposals, seen = [], set()
    for round_proposals in zip_longest(*per_state):
        if budget.deadline_exceeded:
            break
        for proposal in round_proposals:
            if proposal is None or proposal.key in seen:
                continue
            seen.add(proposal.key)
            proposals.append(proposal)
            if len(proposals) == config.max_quartets:
                break
        if len(proposals) == config.max_quartets:
            break
    budget.record_stage("cold_sparse_quartets_ms", start)
    recovery = recover_from_quartets(candidates, proposals, camera, budget=budget,
                                    facelet_state_id=facelet_state_id, native=native)
    return ColdStartReport(recovery.status, centers, scored, len(retained), limit_reached,
                           tuple(proposals), recovery,
                           "Bounded colored-center branch; physical identity and symmetric-mode acceptance remain uncalibrated.",
                           len(modes), len(centers.proposals)-len(modes), attempted, tuple(sorted(angles_seen)),
                           tuple(sorted({row[5] for row in retained})), len(eligible), len(eligible)-len(retained))
