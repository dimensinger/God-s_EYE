"""Bounded correspondence proposals from current evidence and a pose prior.

These are proposals, not accepted physical identities. Uniform center identity
probabilities cannot create a reliable AP3P branch. No GT or fixture identifier
is read, and expensive root/refinement calls remain the caller's responsibility.
"""
from __future__ import annotations
from dataclasses import dataclass
from itertools import combinations, product
import math
import cv2
import numpy as np
from core.utils.cube_model import CENTERS_3D
from .algebraic_adapter import axis_canonicalization
from .association import AssociationResult, AssociationConfig, _edge
from .hypotheses import PoseState
from .minimal_seed import image_bearings
from .observations import KeypointKind
from .refinement import RefinementConfig, linearize_observation


@dataclass(frozen=True)
class QuartetProposal:
    axis: str
    pairs: tuple[tuple[int, int], ...]  # candidate ID, global corner model ID
    center_pairs: tuple[tuple[int, int], ...]
    hard_identity_count: int
    association_cost: float
    image_area_px2: float
    quotient_condition: float | None
    source: str

    @property
    def key(self):
        return self.axis, self.pairs, self.center_pairs


@dataclass(frozen=True)
class QuartetReport:
    proposals: tuple[QuartetProposal, ...]
    examined_quartets: int
    same_layer_rejections: int
    near_ray_rejections: int
    deadline_exceeded: bool


def _expired(budget):
    return budget is not None and budget.deadline_exceeded


def _candidates_by_id(candidates):
    values = tuple(candidates)
    result = {item.candidate_id: item for item in values}
    if len(result) != len(values):
        raise ValueError("candidate IDs must be unique")
    if len({item.timestamp_s for item in values}) > 1:
        raise ValueError("proposals require observations from one measurement time")
    return result


def propose_matched_quartets(candidates, association: AssociationResult, camera,
                             *, axis, prior=None, budget=None, max_proposals=68,
                             minimum_ray_separation_rad=1e-6):
    """Enumerate the at most 68 mixed-layer quartets of a one-to-one match.

    The first proposal minimizes discrete association cost, then maximizes
    coverage. The next two, where possible, omit the first sample's least
    credible observations. Quotient conditioning uses the seven non-gauge
    singular values and is only available when a real prior was supplied.
    """
    if isinstance(max_proposals, bool) or not isinstance(max_proposals, int) or not 1 <= max_proposals <= 68:
        raise ValueError("max_proposals must be within 1..68")
    if not math.isfinite(minimum_ray_separation_rad) or not 0 < minimum_ray_separation_rad < .01:
        raise ValueError("a small positive ray separation is required")
    if prior is not None and prior.axis != axis:
        raise ValueError("prior axis differs from the proposed axis")
    mapping = axis_canonicalization(axis)
    by_id = _candidates_by_id(candidates)
    matches = sorted(association.matches, key=lambda match: match.model_id)
    for match in matches:
        if match.candidate_id not in by_id:
            raise ValueError("association references an absent candidate")
        candidate = by_id[match.candidate_id]
        expected = KeypointKind.CORNER if match.model_id >= 6 else KeypointKind.CENTER
        if candidate.kind is not expected or (candidate.hard_identity is not None and candidate.hard_identity != match.model_id):
            raise ValueError("association contradicts kind or hard identity")
    corners = [match for match in matches if match.model_id >= 6]
    center_pairs = tuple((m.candidate_id, m.model_id) for m in matches if m.model_id < 6)
    if len(corners) < 4 or _expired(budget):
        return QuartetReport((), 0, 0, 0, _expired(budget))
    rays = image_bearings(np.array([by_id[m.candidate_id].xy_full_px for m in corners]), camera)
    ray_by_id = dict(zip((m.candidate_id for m in corners), rays))
    jacobians = {}
    if prior is not None:
        scales = RefinementConfig().parameter_scales
        for match in corners:
            if _expired(budget):
                return QuartetReport((), 0, 0, 0, True)
            candidate = by_id[match.candidate_id]
            jacobian = linearize_observation(prior, match.model_id, candidate.xy_full_px, camera).residual_jacobian
            jacobians[match.model_id] = np.linalg.solve(np.linalg.cholesky(candidate.covariance_full_px2), jacobian) * scales
    proposals, examined, same_layer, near_ray = [], 0, 0, 0
    for quartet in combinations(corners, 4):
        if _expired(budget):
            break
        examined += 1
        layers = [mapping.corner_physical_to_canonical[m.model_id-6] < 4 for m in quartet]
        if all(layers) or not any(layers):
            same_layer += 1
            continue
        quartet_rays = [ray_by_id[m.candidate_id] for m in quartet]
        if any(np.linalg.norm(a-b) < 2*math.sin(minimum_ray_separation_rad/2) for a, b in combinations(quartet_rays, 2)):
            near_ray += 1
            continue
        points = np.array([by_id[m.candidate_id].xy_full_px for m in quartet])
        area = float(cv2.contourArea(cv2.convexHull(points.astype(np.float32))))
        condition = None
        if jacobians:
            singular = np.linalg.svd(np.vstack([jacobians[m.model_id] for m in quartet]), compute_uv=False)
            condition = float(singular[0]/max(singular[-2], np.finfo(float).tiny))
        proposals.append(QuartetProposal(
            axis, tuple((m.candidate_id, m.model_id) for m in quartet), center_pairs,
            sum(by_id[m.candidate_id].hard_identity == m.model_id for m in quartet),
            sum(m.edge_cost for m in quartet), area, condition,
            "prior_association" if prior is not None else "supplied_association_unverified",
        ))
    proposals.sort(key=lambda p: (-p.hard_identity_count, p.association_cost, -p.image_area_px2,
                                 p.quotient_condition if p.quotient_condition is not None else 0, p.pairs))
    if proposals and max_proposals > 1:
        first, remainder = proposals[0], proposals[1:]
        costs = {m.candidate_id: m.edge_cost for m in corners}
        suspects = sorted(first.pairs, key=lambda pair: (-costs[pair[0]], pair))[:2]
        selected = [first]
        for suspect, _ in suspects:
            alternative = next((p for p in remainder if all(pair[0] != suspect for pair in p.pairs)), None)
            if alternative is not None:
                selected.append(alternative)
                remainder.remove(alternative)
        proposals = selected+remainder
    return QuartetReport(tuple(proposals[:max_proposals]), examined, same_layer, near_ray, _expired(budget))


@dataclass(frozen=True)
class CenterPoseProposal:
    rotation: np.ndarray
    translation: np.ndarray
    center_pairs: tuple[tuple[int, int], ...]
    identity_nll: float
    center_reprojection_rms_px: float
    source: str = "AP3P_CENTER_IDENTITIES_REQUIRE_FULL_VALIDATION"


@dataclass(frozen=True)
class CenterProposalReport:
    proposals: tuple[CenterPoseProposal, ...]
    identity_branches: int
    p3p_calls: int
    deadline_exceeded: bool
    reason: str | None
    total_identity_branches: int = 0
    pruned_identity_branches: int = 0
    observed_triplets_considered: int = 0
    observed_triplets_selected: int = 0
    candidate_limit_pruned: int = 0
    degenerate_triplets_rejected: int = 0
    invisible_solutions_rejected: int = 0
    truncation_reason: str | None = None


@dataclass(frozen=True)
class _CenterIdentityBranch:
    nll: float
    pairs: tuple[tuple[int, int], ...]
    observed_ids: tuple[int, int, int]
    image_area_px2: float
    ray_triangle_quality: float


def _diverse_center_branch_order(branches):
    """Put one spatially useful observation triplet before identity repeats."""
    buckets = {}
    for branch in branches:
        buckets.setdefault(branch.observed_ids, []).append(branch)
    for values in buckets.values():
        values.sort(key=lambda item: (item.nll, -item.image_area_px2, item.pairs))

    ordered, covered_ids = [], set()
    remaining = set(buckets)
    while remaining:
        if not ordered:
            triplet = min(
                remaining,
                key=lambda key: (
                    buckets[key][0].nll,
                    -buckets[key][0].ray_triangle_quality,
                    -buckets[key][0].image_area_px2,
                    key,
                ),
            )
        else:
            triplet = min(
                remaining,
                key=lambda key: (
                    -len(set(key) - covered_ids),
                    -buckets[key][0].ray_triangle_quality,
                    buckets[key][0].nll,
                    -buckets[key][0].image_area_px2,
                    key,
                ),
            )
        ordered.append(buckets[triplet].pop(0))
        covered_ids.update(triplet)
        remaining.remove(triplet)

    # Only after every observation triplet has had one chance may alternate
    # identity assignments from the same pixels consume another AP3P slot.
    while any(buckets.values()):
        for triplet in sorted(buckets):
            if buckets[triplet]:
                ordered.append(buckets[triplet].pop(0))
    return ordered, len(buckets)


def propose_three_center_poses(candidates, camera, *, budget=None,
                               minimum_identity_probability=.35,
                               minimum_existence_probability=.4,
                               max_identity_branches=8):
    """AP3P for up to eight diverse, non-opposite three-center assignments.

    At most eight observed centers enter the beam, and each keeps two soft
    identities. Unknown remains an abstention; no forced argmax identity is
    synthesized from a uniform distribution. Distinct observed triplets and
    their image coverage get a turn before repeated identity assignments from
    the same pixels. Thresholds are uncalibrated development settings, not
    probabilities of final pose correctness.
    """
    if (not 0 < minimum_identity_probability <= 1 or not 0 <= minimum_existence_probability <= 1
            or isinstance(max_identity_branches, bool) or not isinstance(max_identity_branches, int)
            or not 1 <= max_identity_branches <= 8):
        raise ValueError("invalid bounded center proposal settings")
    by_id = _candidates_by_id(candidates)
    centers = []
    for candidate in by_id.values():
        if candidate.kind is not KeypointKind.CENTER or candidate.detector_confidence < minimum_existence_probability:
            continue
        if candidate.hard_identity is not None:
            choices = [(candidate.hard_identity, 1.0)]
        else:
            order = sorted(range(6), key=lambda i: (-candidate.identity_probability[i], i))[:2]
            choices = [(i, float(candidate.identity_probability[i])) for i in order if candidate.identity_probability[i] >= minimum_identity_probability]
        if choices:
            centers.append((candidate, choices))
    centers.sort(key=lambda entry: (-entry[0].detector_confidence*entry[1][0][1], entry[0].candidate_id))
    candidate_limit_pruned = max(0, len(centers)-8)
    centers = centers[:8]
    if len(centers) < 3:
        return CenterProposalReport(
            (), 0, 0, _expired(budget), "FEWER_THAN_THREE_RELIABLE_CENTER_IDENTITIES",
            candidate_limit_pruned=candidate_limit_pruned,
            truncation_reason="CENTER_CANDIDATE_CAP_8" if candidate_limit_pruned else None,
        )
    branches = []
    degenerate_triplets = 0
    for group in combinations(centers, 3):
        if _expired(budget):
            break
        duplicate_groups = [item[0].duplicate_group_id for item in group if item[0].duplicate_group_id is not None]
        if len(set(duplicate_groups)) != len(duplicate_groups):
            continue
        observed_ids = tuple(sorted(item[0].candidate_id for item in group))
        pixels = np.array([item[0].xy_full_px for item in group], dtype=np.float64)
        bearings = image_bearings(pixels, camera)
        twice_area = float(np.linalg.norm(np.cross(
            bearings[1]-bearings[0], bearings[2]-bearings[0],
        )))
        if twice_area < 1e-10:
            degenerate_triplets += 1
            continue
        side_sq_sum = sum(float(np.sum((a-b)**2)) for a, b in combinations(bearings, 2))
        triangle_quality = float(np.clip(2*math.sqrt(3)*twice_area/side_sq_sum, 0, 1))
        image_area = float(cv2.contourArea(cv2.convexHull(pixels.astype(np.float32))))
        for options in product(*(item[1] for item in group)):
            ids = tuple(option[0] for option in options)
            if len(set(ids)) != 3 or any(float(CENTERS_3D[i] @ CENTERS_3D[j]) < 0 for i, j in combinations(ids, 2)):
                continue
            pairs = tuple(sorted((item[0].candidate_id, identity) for item, identity in zip(group, ids)))
            nll = -sum(math.log(max(1e-12, option[1]*item[0].detector_confidence)) for item, option in zip(group, options))
            branches.append(_CenterIdentityBranch(
                nll, pairs, observed_ids, image_area, triangle_quality,
            ))
    branches = sorted(set(branches), key=lambda item: (
        item.nll, -item.ray_triangle_quality, -item.image_area_px2, item.pairs,
    ))
    ordered_branches, observed_triplets = _diverse_center_branch_order(branches)
    selected_branches = ordered_branches[:max_identity_branches]
    truncation_reasons = []
    if candidate_limit_pruned:
        truncation_reasons.append("CENTER_CANDIDATE_CAP_8")
    if len(ordered_branches) > len(selected_branches):
        truncation_reasons.append("MAX_P3P_CALLS_AFTER_OBSERVATION_DIVERSITY")
    if degenerate_triplets:
        truncation_reasons.append("DEGENERATE_OBSERVED_TRIPLETS_REJECTED")
    results, calls, invisible = [], 0, 0
    for branch in selected_branches:
        if _expired(budget):
            break
        nll, pairs = branch.nll, branch.pairs
        objects = np.array([CENTERS_3D[identity] for _, identity in pairs], dtype=np.float64)
        pixels = np.array([by_id[cid].xy_full_px for cid, _ in pairs], dtype=np.float64)
        bearings = image_bearings(pixels, camera)
        normalized = np.ascontiguousarray(bearings[:, :2]/bearings[:, 2:3])
        calls += 1
        try:
            count, rvecs, tvecs = cv2.solveP3P(
                objects, normalized, np.eye(3), None, flags=cv2.SOLVEPNP_AP3P,
            )
        except cv2.error:
            invisible += 1
            continue
        if not count or rvecs is None or tvecs is None:
            invisible += 1
            continue
        for rvec, tvec in zip(rvecs[:count], tvecs[:count]):
            if _expired(budget):
                break
            rotation, _ = cv2.Rodrigues(rvec)
            translation = np.asarray(tvec).reshape(3)
            camera_points = objects @ rotation.T+translation
            if not np.isfinite(camera_points).all() or np.any(camera_points[:, 2] <= 0):
                invisible += 1
                continue
            # A surface center must face the camera in this hypothesis.
            if np.any(np.einsum("ij,ij->i", objects @ rotation.T, -camera_points) <= 0):
                invisible += 1
                continue
            projected, _ = cv2.projectPoints(camera_points, np.zeros(3), np.zeros(3), np.eye(3), camera.distortion_coefficients)
            projected = np.column_stack((projected.reshape(-1, 2), np.ones(3))) @ camera.intrinsic_matrix.T
            error = float(np.sqrt(np.mean(np.sum((projected[:, :2]/projected[:, 2:3]-pixels)**2, axis=1))))
            rotation.setflags(write=False)
            translation.setflags(write=False)
            results.append(CenterPoseProposal(rotation, translation, pairs, nll, error))
    results.sort(key=lambda p: (p.identity_nll, p.center_reprojection_rms_px, p.center_pairs))
    reason = None if results else (
        "BUDGET_EXHAUSTED" if _expired(budget) else "NO_VISIBLE_POSITIVE_DEPTH_CENTER_SEED"
    )
    return CenterProposalReport(
        tuple(results), len(selected_branches), calls, _expired(budget), reason,
        total_identity_branches=len(branches),
        pruned_identity_branches=max(0, len(branches)-len(selected_branches)),
        observed_triplets_considered=observed_triplets+degenerate_triplets,
        observed_triplets_selected=len({branch.observed_ids for branch in selected_branches}),
        candidate_limit_pruned=candidate_limit_pruned,
        degenerate_triplets_rejected=degenerate_triplets,
        invisible_solutions_rejected=invisible,
        truncation_reason=";".join(truncation_reasons) or None,
    )


def coarse_layer_states(center_proposal, *, axes=("x", "y", "z"),
                        facelet_state_id="unknown", budget=None):
    """Yield at most 75 projection-only states; this helper never optimizes."""
    axes = tuple(axes)
    if not axes or len(set(axes)) != len(axes) or any(axis not in ("x", "y", "z") for axis in axes):
        raise ValueError("one to three distinct active axes required")
    # Start near zero, then expand. Boundary identities still need the caller's
    # cumulative move-state normalization before any accepted output.
    angles = np.radians([0, -22.5, 22.5, -45, 45])
    for theta in product(angles, repeat=2):
        for axis in axes:
            if _expired(budget):
                return
            yield PoseState(center_proposal.rotation, center_proposal.translation,
                            np.asarray(theta), axis, facelet_state_id)


@dataclass(frozen=True)
class SparseQuartetReport:
    proposals: tuple[QuartetProposal, ...]
    feasible_edge_count: int
    retained_edge_count: int
    expanded_partial_count: int
    beam_pruned_count: int
    deadline_exceeded: bool
    expanded_model_count: int = 0
    diversity_edges_added: int = 0
    competition_pruned_edge_count: int = 0
    per_model_edge_cap: int = 4
    maximum_retained_edge_count: int = 32
    truncation_reason: str | None = None


def _observation_group_key(candidate):
    return (("candidate", candidate.candidate_id) if candidate.duplicate_group_id is None
            else ("duplicate", candidate.duplicate_group_id))


def _retain_competitive_edges(options, by_id, *, edge_cap=4):
    """Keep the ordinary best two, then add bounded observation diversity."""
    selected = list(options[:2])
    remaining = list(options[2:])
    while remaining and len(selected) < edge_cap:
        selected_groups = {_observation_group_key(by_id[item[1]]) for item in selected}
        selected_points = [by_id[item[1]].xy_full_px for item in selected]

        def diversity_key(item):
            candidate = by_id[item[1]]
            group_novel = _observation_group_key(candidate) not in selected_groups
            separation = min(float(np.sum((candidate.xy_full_px-point)**2))
                             for point in selected_points)
            return (-int(group_novel), -separation, item[0], item[1], item[2])

        chosen = min(remaining, key=diversity_key)
        selected.append(chosen)
        remaining.remove(chosen)
    selected.sort(key=lambda item: (item[2], item[0], item[1]))
    return selected


def _bounded_diverse_partial_beam(options, beam_width, *, reserve_diversity,
                                  edge_ranks=None):
    """Balance model layouts, alternate edges, and coherent rank paths.

    ``edge_ranks`` is the within-model cost rank of each retained edge.  When
    capacity permits, an equal-rank path (second choice for every model, third
    choice for every model, and so on) is retained for each selected layout.
    This is a bounded hedge against correlated localization errors; it is not
    a guarantee for an arbitrary mixture of false observations.
    """
    options.sort()
    distinct, extra, layouts = [], [], set()
    for ranked in options:
        layout = ranked[1]
        if layout not in layouts:
            layouts.add(layout)
            distinct.append(ranked)
        else:
            extra.append(ranked)
    if not extra or reserve_diversity <= 0:
        return [item[2] for item in (distinct+extra)[:beam_width]]

    layout_limit = max(1, beam_width-reserve_diversity)
    selected = distinct[:layout_limit]
    pool = distinct[layout_limit:]+extra
    selected_partials = {item[2] for item in selected}

    # A low-cost false point can occur next to every projected corner.  Pure
    # marginal edge coverage can retain each third-choice edge while pruning
    # the one partial that contains all of them.  Preserve coherent alternate
    # ranks per layout before using the remaining slots for general coverage.
    if edge_ranks is not None and len(selected) < beam_width:
        selected_layouts = {item[1] for item in selected}
        anchors = {}
        for item in pool:
            if item[1] not in selected_layouts:
                continue
            ranks = tuple(edge_ranks[index] for index in item[2])
            if ranks and ranks[0] > 0 and len(set(ranks)) == 1:
                key = (item[1], ranks[0])
                if key not in anchors or item < anchors[key]:
                    anchors[key] = item
        by_anchor_layout = {}
        for (layout, rank), item in anchors.items():
            by_anchor_layout.setdefault(layout, []).append((rank, item))
        for values in by_anchor_layout.values():
            values.sort(key=lambda value: (value[0], value[1]))
        # Round-robin across layouts: with few layouts all coherent ranks fit;
        # under the width-64 cap no one layout consumes the bounded reserve.
        while by_anchor_layout and len(selected) < beam_width:
            for layout in sorted(by_anchor_layout):
                if len(selected) >= beam_width:
                    break
                values = by_anchor_layout[layout]
                _, item = values.pop(0)
                if item[2] not in selected_partials:
                    selected.append(item)
                    selected_partials.add(item[2])
                if not values:
                    del by_anchor_layout[layout]

    pool = [item for item in pool if item[2] not in selected_partials]
    used_by_layout = {}
    globally_used = set()
    for item in selected:
        used_by_layout.setdefault(item[1], set()).update(item[2])
        globally_used.update(item[2])
    by_layout = {}
    for item in pool:
        by_layout.setdefault(item[1], []).append(item)
    # Round-robin prevents one model layout's many low-cost detection variants
    # from consuming every diversity slot before another layout gets one.
    while by_layout and len(selected) < beam_width:
        layout_order = sorted(
            by_layout,
            key=lambda layout: (
                -max(len(set(item[2])-used_by_layout.get(layout, set()))
                     for item in by_layout[layout]),
                min(item[0] for item in by_layout[layout]),
                layout,
            ),
        )
        for layout in layout_order:
            if len(selected) >= beam_width:
                break
            values = by_layout[layout]
            chosen = min(
                values,
                key=lambda item: (
                    -len(set(item[2])-used_by_layout.get(layout, set())),
                    -len(set(item[2])-globally_used),
                    item[0],
                    item[2],
                ),
            )
            selected.append(chosen)
            selected_partials.add(chosen[2])
            used_by_layout.setdefault(layout, set()).update(chosen[2])
            globally_used.update(chosen[2])
            values.remove(chosen)
            if not values:
                del by_layout[layout]
    return [item[2] for item in selected]


def propose_sparse_quartets(candidates, projections, camera, *, axis, budget=None,
                            center_pairs=(), beam_width=64,
                            association_config=AssociationConfig(mahalanobis_gate_sq=36.0)):
    """Injective four-edge beam with two primary and two diversity edges.

    Spatial gates come from a supplied coarse pose projection and its explicit
    covariance, never from GT. Each beam first keeps the best representative
    of many model layouts, while reserving bounded slots for alternate observed
    points when a model has more than two gated competitors. At most four edges
    per each of eight corners (32 total) enter a width-64 beam. Pruning is
    reported: a bounded proposal set is not exhaustive recovery.
    """
    if isinstance(beam_width, bool) or not isinstance(beam_width, int) or not 1 <= beam_width <= 64:
        raise ValueError("beam width must be within 1..64")
    by_id = _candidates_by_id(candidates)
    if sum(c.kind is KeypointKind.CORNER for c in by_id.values()) > 24 or sum(c.kind is KeypointKind.CENTER for c in by_id.values()) > 16:
        raise ValueError("candidate overflow must be handled by spatial coverage before proposing")
    projections = tuple(sorted(projections, key=lambda p: p.model_id))
    if len({p.model_id for p in projections}) != len(projections):
        raise ValueError("model projection IDs must be unique")
    mapping = axis_canonicalization(axis)
    centers = tuple(sorted(center_pairs))
    if (len({cid for cid, _ in centers}) != len(centers) or len({mid for _, mid in centers}) != len(centers)
            or any(cid not in by_id or by_id[cid].kind is not KeypointKind.CENTER or not 0 <= mid < 6
                   or (by_id[cid].hard_identity is not None and by_id[cid].hard_identity != mid) for cid, mid in centers)):
        raise ValueError("center correspondence branch must be an injective compatible assignment")
    center_groups = [by_id[cid].duplicate_group_id for cid, _ in centers if by_id[cid].duplicate_group_id is not None]
    if len(set(center_groups)) != len(center_groups):
        raise ValueError("center branch repeats one detection entity")
    edges, feasible = [], 0
    expanded_models = diversity_added = competition_pruned = 0
    for projection in projections:
        if _expired(budget):
            break
        if projection.model_id < 6:
            continue
        options = []
        for candidate in sorted(by_id.values(), key=lambda c: c.candidate_id):
            if candidate.duplicate_group_id is not None and candidate.duplicate_group_id in center_groups:
                continue
            edge, _ = _edge(candidate, projection, association_config)
            if edge is not None:
                feasible += 1
                options.append((edge.cost, candidate.candidate_id, projection.model_id))
        options.sort()
        if len(options) > 2:
            expanded_models += 1
            retained = _retain_competitive_edges(options, by_id, edge_cap=4)
            diversity_added += max(0, len(retained)-2)
        else:
            retained = options
        competition_pruned += max(0, len(options)-len(retained))
        edges.extend(retained)
    edges.sort(key=lambda edge: (edge[2], edge[0], edge[1]))
    if len(edges) < 4 or _expired(budget):
        reason = "PER_MODEL_EDGE_CAP_4" if competition_pruned else None
        return SparseQuartetReport(
            (), feasible, len(edges), 0, 0, _expired(budget), expanded_models,
            diversity_added, competition_pruned, truncation_reason=reason,
        )
    edge_ranks, counts_by_model = {}, {}
    for index, (_, _, model_id) in enumerate(edges):
        edge_ranks[index] = counts_by_model.get(model_id, 0)
        counts_by_model[model_id] = edge_ranks[index]+1
    used_candidate_ids = sorted({cid for _, cid, _ in edges})
    bearings = image_bearings(np.array([by_id[cid].xy_full_px for cid in used_candidate_ids]), camera)
    ray_by_id = dict(zip(used_candidate_ids, bearings))
    # Each partial stores strictly increasing edge indices; pair permutations
    # cannot create duplicate hypotheses or consume the beam repeatedly.
    beam, expanded, pruned = [()], 0, 0
    for depth in range(1, 5):
        options = []
        for partial in beam:
            if _expired(budget):
                break
            ids = {edges[index][1] for index in partial}
            models = {edges[index][2] for index in partial}
            groups = {by_id[cid].duplicate_group_id for cid in ids if by_id[cid].duplicate_group_id is not None}
            for index in range(partial[-1]+1 if partial else 0, len(edges)):
                if _expired(budget):
                    break
                _, cid, mid = edges[index]
                group = by_id[cid].duplicate_group_id
                if cid in ids or mid in models or (group is not None and group in groups):
                    continue
                if any(np.linalg.norm(ray_by_id[cid]-ray_by_id[old]) < 1e-6 for old in ids):
                    continue
                new = partial+(index,)
                layout = tuple(edges[i][2] for i in new)
                if depth == 4:
                    layers = [mapping.corner_physical_to_canonical[m-6] < 4 for m in layout]
                    if all(layers) or not any(layers):
                        continue
                expanded += 1
                points = np.array([by_id[edges[i][1]].xy_full_px for i in new], dtype=np.float32)
                area = float(cv2.contourArea(cv2.convexHull(points))) if depth >= 3 else 0.0
                hard = sum(by_id[edges[i][1]].hard_identity == edges[i][2] for i in new)
                cost = sum(edges[i][0] for i in new)
                options.append(((-hard, cost, -area, new), layout, new))
        diversity_reserve = min(8, max(1, beam_width//4)) if expanded_models else 0
        beam = _bounded_diverse_partial_beam(
            options, beam_width, reserve_diversity=diversity_reserve,
            edge_ranks=edge_ranks,
        )
        pruned += max(0, len(options)-len(beam))
        if _expired(budget) or not beam:
            break
    proposals = []
    for partial in beam:
        if len(partial) != 4:
            continue
        pairs = tuple((edges[i][1], edges[i][2]) for i in partial)
        points = np.array([by_id[cid].xy_full_px for cid, _ in pairs], dtype=np.float32)
        proposals.append(QuartetProposal(axis, pairs, centers,
            sum(by_id[cid].hard_identity == mid for cid, mid in pairs), sum(edges[i][0] for i in partial),
            float(cv2.contourArea(cv2.convexHull(points))), None, "sparse_coarse_projection_unverified"))
    reasons = []
    if competition_pruned:
        reasons.append("PER_MODEL_EDGE_CAP_4")
    if pruned:
        reasons.append("BEAM_WIDTH_64_WITH_EDGE_COVERAGE_RESERVE" if expanded_models else "BEAM_WIDTH_64")
    return SparseQuartetReport(
        tuple(proposals), feasible, len(edges), expanded, pruned, _expired(budget),
        expanded_models, diversity_added, competition_pruned,
        truncation_reason=";".join(reasons) or None,
    )
