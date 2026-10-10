"""Reference recovery from a proposed association, with one frame budget.

This connects the fixed root solver to the pixel refiner. It does not turn a
development residual threshold into a calibrated tracker acceptance decision.
Unknown identities and competing physical modes remain visible to the caller.
"""
from __future__ import annotations
from dataclasses import dataclass
import math
import numpy as np
from .association import AssociationConfig, associate_keypoints
from .minimal_seed import solve_minimal_seeds
from .proposals import propose_matched_quartets
from .refinement import (
    RefinementConfig, RefinementStatus, project_state, visible_model_keypoint_ids,
    refine_pose_with_single_reassociation,
)


@dataclass(frozen=True)
class RecoveryCandidate:
    seed: object
    quartet: object
    association: object
    score: float
    refinement: object | None = None

    @property
    def state(self):
        return self.seed.state if self.refinement is None else self.refinement.selected.state


@dataclass(frozen=True)
class RecoveryReport:
    status: str
    refined: tuple[RecoveryCandidate, ...]
    pending: tuple[RecoveryCandidate, ...]
    quartets_tested: int
    physical_seed_count: int
    quotient_only_count: int
    algebraic_failures: int
    full_calls_used: int
    full_refinements_used: int
    deadline_exceeded: bool
    stage_timings_ms: dict
    reason: str


def _same_state(first, second):
    return (first.axis == second.axis and first.facelet_state_id == second.facelet_state_id
            and np.linalg.norm(first.rotation-second.rotation) < 1e-5
            and np.linalg.norm(first.translation-second.translation) < 1e-5
            and np.linalg.norm(first.theta_rad-second.theta_rad) < 1e-5)


def _retain_two(candidates):
    retained = []
    for candidate in sorted(candidates, key=lambda c: (c.score, c.quartet.key, c.seed.root_index)):
        if not any(_same_state(candidate.state, old.state) for old in retained):
            retained.append(candidate)
        if len(retained) == 2:
            break
    return retained


def recover_from_association(candidates, association, camera, *, axis, budget,
                             prior=None, facelet_state_id="unknown", native=True,
                             association_config=AssociationConfig(),
                             refinement_config=RefinementConfig(),
                             refinement_headroom_ms=5.0):
    """Try mixed-layer quartets, score all observations, refine at most twice.

    ``budget`` may already contain a failed prediction refinement. Root calls
    reserve themselves in ``solve_minimal_seeds``; this function never reserves
    them a second time. Counts in the report are cumulative for the whole frame.
    Headroom is a scheduling heuristic, not a hard real-time promise.
    """
    if not math.isfinite(refinement_headroom_ms) or refinement_headroom_ms < 0:
        raise ValueError("refinement headroom must be finite and nonnegative")
    candidates = tuple(candidates)
    by_id = {candidate.candidate_id: candidate for candidate in candidates}
    start = budget.clock()
    proposals = propose_matched_quartets(candidates, association, camera, axis=axis,
                                        prior=prior, budget=budget)
    budget.record_stage("quartet_proposals_ms", start)
    return recover_from_quartets(candidates, proposals.proposals, camera, budget=budget,
        facelet_state_id=facelet_state_id, native=native, association_config=association_config,
        refinement_config=refinement_config, refinement_headroom_ms=refinement_headroom_ms)


def recover_from_quartets(candidates, proposals, camera, *, budget,
                         facelet_state_id="unknown", native=True,
                         association_config=AssociationConfig(),
                         refinement_config=RefinementConfig(), refinement_headroom_ms=5.0):
    """Run already proposed correspondence branches with the same bounded core."""
    if not math.isfinite(refinement_headroom_ms) or refinement_headroom_ms < 0:
        raise ValueError("refinement headroom must be finite and nonnegative")
    candidates = tuple(candidates)
    by_id = {candidate.candidate_id: candidate for candidate in candidates}
    if len(by_id) != len(candidates) or len({candidate.timestamp_s for candidate in candidates}) > 1:
        raise ValueError("unique observations from a single measurement time required")
    pending, refined = [], []
    tested = physical = quotient = failures = 0
    for proposal in proposals:
        if budget.deadline_exceeded or budget.full_calls_used >= budget.max_full_calls:
            break
        if pending and budget.remaining_ms <= refinement_headroom_ms:
            break
        pixels = np.array([by_id[cid].xy_full_px for cid, _ in proposal.pairs])
        centers = np.array([by_id[cid].xy_full_px for cid, _ in proposal.center_pairs]).reshape(-1, 2)
        start = budget.clock()
        try:
            result = solve_minimal_seeds(pixels, [identity for _, identity in proposal.pairs], camera,
                axis=proposal.axis, center_pixels=centers, center_model_ids=[identity for _, identity in proposal.center_pairs],
                facelet_state_id=facelet_state_id, budget=budget, native=native)
        finally:
            budget.record_stage("full_root_and_seed_ms", start)
        if result.status == "BUDGET_EXHAUSTED":
            break
        tested += 1
        if result.status == "ALGEBRAIC_FAILURE":
            failures += 1
            continue
        start = budget.clock()
        for seed in result.seeds:
            if seed.state is None:
                quotient += 1
                continue
            physical += 1
            if budget.deadline_exceeded:
                break
            try:
                ids = visible_model_keypoint_ids(seed.state)
                projections = project_state(seed.state, camera, ids)
                current = associate_keypoints(candidates, projections, association_config)
            except (ValueError, np.linalg.LinAlgError):
                continue
            # Full outlier/miss costs are present. An exact quartet residual
            # alone cannot promote a seed that explains too few observations.
            if len(current.matches) < 4:
                continue
            pending = _retain_two(pending+[RecoveryCandidate(seed, proposal, current, current.total_cost)])
        budget.record_stage("seed_full_observation_scoring_ms", start)
    for candidate in pending:
        if budget.deadline_exceeded or budget.full_refinements_used >= budget.max_full_refinements:
            break
        start = budget.clock()
        try:
            result = refine_pose_with_single_reassociation(candidate.state, candidates, candidate.association, camera,
                budget=budget, visible_model_ids=visible_model_keypoint_ids(candidate.state),
                refinement_config=refinement_config, association_config=association_config)
        finally:
            budget.record_stage("recovery_joint_refinement_ms", start)
        selected = result.selected
        if selected.status in (RefinementStatus.BUDGET_EXHAUSTED, RefinementStatus.INSUFFICIENT_MATCHES,
                               RefinementStatus.INVALID_INITIAL_STATE, RefinementStatus.NUMERICAL_FAILURE):
            continue
        second = result.selected_stage == "second"
        score = result.second_full_observation_cost if second else result.first_full_observation_cost
        current = result.reassociated if second else result.initial_association
        if math.isfinite(score):
            refined.append(RecoveryCandidate(candidate.seed, candidate.quartet, current, score, result))
    refined.sort(key=lambda candidate: candidate.score)
    still_pending = [candidate for candidate in pending if not any(
        candidate.quartet.key == item.quartet.key and candidate.seed.root_index == item.seed.root_index for item in refined)]
    if refined:
        status = "REFINED_CANDIDATES_REQUIRE_ONLINE_GATE"
        reason = "Identity ambiguity, data rank and confidence need the online gate; no pose has been accepted into a tracker."
    elif budget.deadline_exceeded:
        status, reason = "BUDGET_EXHAUSTED", "The shared soft frame deadline expired; unrefined candidates cannot become tracked poses."
    elif quotient and not physical:
        status, reason = "QUOTIENT_ONLY", "No supported off-axis center split; independent layer angles are unavailable."
    elif pending:
        status, reason = "UNREFINED_CANDIDATES", "No remaining refinement budget or no scorable refinement."
    else:
        status, reason = "NO_RECOVERY_CANDIDATE", "No observation-consistent physical seed in this bounded association branch."
    return RecoveryReport(status, tuple(refined), tuple(still_pending), tested, physical, quotient, failures,
                          budget.full_calls_used, budget.full_refinements_used, budget.deadline_exceeded,
                          dict(budget.stage_timings_ms), reason)
