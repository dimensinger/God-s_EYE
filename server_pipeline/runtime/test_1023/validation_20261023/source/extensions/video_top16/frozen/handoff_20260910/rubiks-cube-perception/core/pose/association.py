"""带拒配的一对一关键点关联。

输入和输出都使用原图像素坐标。重复候选组在组级别共享一个容量，因此一个
检测实体最多只能占用一个模型点；模型点同样只有一个容量。虚拟行/列允许候选
成为外点，也允许可见模型点漏检。
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Iterable, Mapping, Sequence

import numpy as np
from scipy.optimize import linear_sum_assignment

from .observations import KeypointCandidate, KeypointKind, ModelProjection, model_kind


@dataclass(frozen=True)
class AssociationConfig:
    mahalanobis_gate_sq: float = 9.21
    identity_nll_weight: float = 1.0
    kind_nll_weight: float = 0.25
    existence_nll_weight: float = 0.5
    outlier_base_cost: float = 1.0
    miss_cost: float = 4.0
    probability_floor: float = 1e-6
    forbidden_cost: float = 1e12

    def __post_init__(self):
        finite_positive = (
            "mahalanobis_gate_sq", "outlier_base_cost", "miss_cost",
            "probability_floor", "forbidden_cost",
        )
        for name in finite_positive:
            value = float(getattr(self, name))
            if not math.isfinite(value) or value <= 0.0:
                raise ValueError(f"{name} must be positive and finite")
        for name in ("identity_nll_weight", "kind_nll_weight", "existence_nll_weight"):
            value = float(getattr(self, name))
            if not math.isfinite(value) or value < 0.0:
                raise ValueError(f"{name} must be nonnegative and finite")
        if self.probability_floor >= 0.5:
            raise ValueError("probability_floor must be below 0.5")


@dataclass(frozen=True)
class AssociationMatch:
    candidate_id: int
    model_id: int
    duplicate_group_id: int | None
    mahalanobis_sq: float
    residual_full_px: tuple[float, float]
    edge_cost: float

    def __post_init__(self):
        model_kind(self.model_id)
        if self.candidate_id < 0:
            raise ValueError("candidate_id must be nonnegative")
        if self.duplicate_group_id is not None and self.duplicate_group_id < 0:
            raise ValueError("duplicate_group_id must be nonnegative")
        if (not math.isfinite(float(self.mahalanobis_sq)) or self.mahalanobis_sq < 0.0
                or not math.isfinite(float(self.edge_cost))
                or len(self.residual_full_px) != 2
                or not all(math.isfinite(float(value)) for value in self.residual_full_px)):
            raise ValueError("association match diagnostics must be finite")


@dataclass(frozen=True)
class AssociationResult:
    matches: tuple[AssociationMatch, ...]
    outlier_candidate_ids: tuple[int, ...]
    missed_model_ids: tuple[int, ...]
    total_cost: float
    feasible_edge_count: int
    gated_edge_count: int

    def __post_init__(self):
        candidate_ids = [match.candidate_id for match in self.matches]
        model_ids = [match.model_id for match in self.matches]
        duplicate_groups = [match.duplicate_group_id for match in self.matches
                            if match.duplicate_group_id is not None]
        if len(candidate_ids) != len(set(candidate_ids)):
            raise ValueError("matches violate candidate capacity one")
        if len(model_ids) != len(set(model_ids)):
            raise ValueError("matches violate model capacity one")
        if len(duplicate_groups) != len(set(duplicate_groups)):
            raise ValueError("matches violate duplicate-group capacity one")
        if len(self.outlier_candidate_ids) != len(set(self.outlier_candidate_ids)):
            raise ValueError("outlier candidate IDs must be unique")
        if len(self.missed_model_ids) != len(set(self.missed_model_ids)):
            raise ValueError("missed model IDs must be unique")
        if set(candidate_ids).intersection(self.outlier_candidate_ids):
            raise ValueError("a matched candidate cannot also be an outlier")
        if set(model_ids).intersection(self.missed_model_ids):
            raise ValueError("a matched model cannot also be missed")
        if not math.isfinite(float(self.total_cost)):
            raise ValueError("association total_cost must be finite")
        if self.feasible_edge_count < 0 or self.gated_edge_count < 0:
            raise ValueError("edge counts must be nonnegative")

    @property
    def candidate_to_model(self) -> dict[int, int]:
        return {match.candidate_id: match.model_id for match in self.matches}

    @property
    def model_to_candidate(self) -> dict[int, int]:
        return {match.model_id: match.candidate_id for match in self.matches}


@dataclass(frozen=True)
class _Edge:
    cost: float
    mahalanobis_sq: float
    residual: tuple[float, float]


def _negative_log(probability: float, floor: float) -> float:
    return -math.log(max(floor, min(1.0 - floor, float(probability))))


def _outlier_cost(candidate: KeypointCandidate, config: AssociationConfig) -> float:
    # 高置信检测被丢弃的代价更高，但置信度不参与定位协方差。
    return config.outlier_base_cost + config.existence_nll_weight * _negative_log(
        1.0 - candidate.detector_confidence, config.probability_floor
    )


def _matched_discrete_cost(candidate: KeypointCandidate, model_id: int,
                           config: AssociationConfig) -> float:
    expected_kind = model_kind(model_id)
    kind_index = 0 if expected_kind is KeypointKind.CORNER else 1
    return (
        config.identity_nll_weight * _negative_log(
            candidate.identity_probability[model_id], config.probability_floor
        )
        + config.kind_nll_weight * _negative_log(
            candidate.kind_probability[kind_index], config.probability_floor
        )
        + config.existence_nll_weight * _negative_log(
            candidate.detector_confidence, config.probability_floor
        )
    )


def _edge(candidate: KeypointCandidate, projection: ModelProjection,
          config: AssociationConfig) -> tuple[_Edge | None, bool]:
    expected_kind = model_kind(projection.model_id)
    if not projection.visible or candidate.kind is not expected_kind:
        return None, False
    if candidate.hard_identity is not None and candidate.hard_identity != projection.model_id:
        return None, False

    covariance = candidate.covariance_full_px2
    if projection.prediction_covariance_px2 is not None:
        covariance = covariance + projection.prediction_covariance_px2
    residual = candidate.xy_full_px - projection.xy_full_px
    try:
        mahalanobis_sq = float(residual @ np.linalg.solve(covariance, residual))
    except np.linalg.LinAlgError:
        return None, False
    if not math.isfinite(mahalanobis_sq) or mahalanobis_sq > config.mahalanobis_gate_sq:
        return None, True

    cost = 0.5 * mahalanobis_sq + _matched_discrete_cost(
        candidate, projection.model_id, config
    )
    return _Edge(cost, mahalanobis_sq, (float(residual[0]), float(residual[1]))), False


def _associate_keypoints_scalar_reference(
        candidates: Sequence[KeypointCandidate],
        projections: Sequence[ModelProjection],
        config: AssociationConfig = AssociationConfig(),
        ) -> AssociationResult:
    """Original scalar implementation retained as a semantic test oracle."""
    candidates = tuple(sorted(candidates, key=lambda item: item.candidate_id))
    projections = tuple(sorted(projections, key=lambda item: item.model_id))
    candidate_ids = [item.candidate_id for item in candidates]
    model_ids = [item.model_id for item in projections]
    if len(candidate_ids) != len(set(candidate_ids)):
        raise ValueError("candidate_id values must be unique")
    if len(model_ids) != len(set(model_ids)):
        raise ValueError("model_id values must be unique")

    groups_by_key: dict[tuple[str, int], list[KeypointCandidate]] = {}
    for candidate in candidates:
        key = (("candidate", candidate.candidate_id) if candidate.duplicate_group_id is None
               else ("duplicate", candidate.duplicate_group_id))
        groups_by_key.setdefault(key, []).append(candidate)
    group_keys = sorted(groups_by_key)
    groups = [tuple(groups_by_key[key]) for key in group_keys]
    group_count = len(groups)
    model_count = len(projections)

    if group_count == 0 and model_count == 0:
        return AssociationResult((), (), (), 0.0, 0, 0)

    size = group_count + model_count
    matrix = np.full((size, size), config.forbidden_cost, dtype=np.float64)
    edges: dict[tuple[int, int], tuple[KeypointCandidate, _Edge]] = {}
    outlier_costs = {candidate.candidate_id: _outlier_cost(candidate, config)
                     for candidate in candidates}
    gated_edge_count = 0
    feasible_edge_count = 0

    for group_index, group in enumerate(groups):
        for model_index, projection in enumerate(projections):
            best: tuple[KeypointCandidate, _Edge] | None = None
            best_delta = math.inf
            for candidate in group:
                edge, gated = _edge(candidate, projection, config)
                gated_edge_count += int(gated)
                if edge is None:
                    continue
                feasible_edge_count += 1
                delta = edge.cost - outlier_costs[candidate.candidate_id]
                if (delta < best_delta or
                        (math.isclose(delta, best_delta) and best is not None
                         and candidate.candidate_id < best[0].candidate_id)):
                    best_delta = delta
                    best = candidate, edge
            if best is not None:
                matrix[group_index, model_index] = best_delta
                edges[(group_index, model_index)] = best
        # 该组拒配；未选候选的外点代价已经包含在公共基线中。
        matrix[group_index, model_count + group_index] = 0.0

    for model_index, projection in enumerate(projections):
        miss = config.miss_cost if projection.visible else 0.0
        matrix[group_count + model_index, model_index] = miss
    if group_count and model_count:
        matrix[group_count:, model_count:] = 0.0

    row_ind, col_ind = linear_sum_assignment(matrix)
    selected: list[AssociationMatch] = []
    assignment_cost = 0.0
    for row, col in zip(row_ind.tolist(), col_ind.tolist()):
        assignment_cost += float(matrix[row, col])
        if row < group_count and col < model_count and (row, col) in edges:
            candidate, edge = edges[(row, col)]
            selected.append(AssociationMatch(
                candidate_id=candidate.candidate_id,
                model_id=projections[col].model_id,
                duplicate_group_id=candidate.duplicate_group_id,
                mahalanobis_sq=edge.mahalanobis_sq,
                residual_full_px=edge.residual,
                edge_cost=edge.cost,
            ))

    selected.sort(key=lambda item: (item.model_id, item.candidate_id))
    matched_candidates = {item.candidate_id for item in selected}
    matched_models = {item.model_id for item in selected}
    outliers = tuple(item.candidate_id for item in candidates
                     if item.candidate_id not in matched_candidates)
    missed = tuple(item.model_id for item in projections
                   if item.visible and item.model_id not in matched_models)
    total_cost = sum(outlier_costs.values()) + assignment_cost
    return AssociationResult(
        matches=tuple(selected),
        outlier_candidate_ids=outliers,
        missed_model_ids=missed,
        total_cost=float(total_cost),
        feasible_edge_count=feasible_edge_count,
        gated_edge_count=gated_edge_count,
    )


def _batched_edge_arrays(
        candidates: Sequence[KeypointCandidate],
        projections: Sequence[ModelProjection],
        config: AssociationConfig,
        ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Evaluate scalar ``_edge`` geometry and costs in bounded NumPy batches.

    Candidate dataclasses guarantee positive-definite measurement covariance;
    projection prediction covariance may be positive semidefinite.  Their sum
    is therefore positive definite.  If a stacked solve nevertheless fails,
    the whole compatible subset falls back to ``_edge`` without adding jitter
    or changing a gate comparison.
    """
    candidate_count = len(candidates)
    projection_count = len(projections)
    residuals = np.empty((candidate_count, projection_count, 2), dtype=np.float64)
    mahalanobis_sq = np.full(
        (candidate_count, projection_count), np.nan, dtype=np.float64
    )
    feasible = np.zeros((candidate_count, projection_count), dtype=bool)
    gated = np.zeros((candidate_count, projection_count), dtype=bool)
    if candidate_count == 0 or projection_count == 0:
        return residuals, mahalanobis_sq, feasible, gated

    candidate_xy = np.stack([candidate.xy_full_px for candidate in candidates])
    projection_xy = np.stack([projection.xy_full_px for projection in projections])
    residuals[:] = candidate_xy[:, None, :] - projection_xy[None, :, :]
    candidate_is_corner = np.fromiter(
        (candidate.kind is KeypointKind.CORNER for candidate in candidates),
        dtype=bool,
        count=candidate_count,
    )
    projection_is_corner = np.fromiter(
        (projection.model_id >= 6 for projection in projections),
        dtype=bool,
        count=projection_count,
    )
    visible = np.fromiter(
        (projection.visible for projection in projections),
        dtype=bool,
        count=projection_count,
    )
    compatible = (
        visible[None, :]
        & (candidate_is_corner[:, None] == projection_is_corner[None, :])
    )
    hard_identity = np.fromiter(
        (-1 if candidate.hard_identity is None else candidate.hard_identity
         for candidate in candidates),
        dtype=np.int64,
        count=candidate_count,
    )
    projection_ids = np.fromiter(
        (projection.model_id for projection in projections),
        dtype=np.int64,
        count=projection_count,
    )
    compatible &= (
        (hard_identity[:, None] < 0)
        | (hard_identity[:, None] == projection_ids[None, :])
    )
    candidate_indices, projection_indices = np.nonzero(compatible)
    if len(candidate_indices) == 0:
        return residuals, mahalanobis_sq, feasible, gated

    candidate_covariance = np.stack([
        candidate.covariance_full_px2 for candidate in candidates
    ])
    prediction_covariance = np.stack([
        (np.zeros((2, 2), dtype=np.float64)
         if projection.prediction_covariance_px2 is None
         else projection.prediction_covariance_px2)
        for projection in projections
    ])
    covariances = (
        candidate_covariance[candidate_indices]
        + prediction_covariance[projection_indices]
    )
    compatible_residuals = residuals[candidate_indices, projection_indices]
    try:
        # The explicit trailing singleton keeps the batched RHS contract the
        # same in NumPy 1.26 and 2.x; NumPy 2 changed how (..., M) is parsed.
        solved = np.linalg.solve(
            covariances, compatible_residuals[..., None]
        )[..., 0]
        values = np.einsum(
            "ni,ni->n", compatible_residuals, solved, optimize=False
        )
        mahalanobis_sq[candidate_indices, projection_indices] = values
        finite = np.isfinite(values)
        within = finite & (values <= config.mahalanobis_gate_sq)
        feasible[candidate_indices, projection_indices] = within
        gated[candidate_indices, projection_indices] = ~within
        # Gate equality is part of the public contract (``>`` rejects, equality
        # passes).  Re-evaluate only the floating boundary band with the scalar
        # oracle so a platform-specific batched LAPACK rounding cannot flip it.
        boundary_scale = np.maximum(
            1.0,
            np.maximum(np.abs(values), abs(config.mahalanobis_gate_sq)),
        )
        boundary = finite & (
            np.abs(values - config.mahalanobis_gate_sq)
            <= 64.0 * np.finfo(np.float64).eps * boundary_scale
        )
        for position in np.flatnonzero(boundary).tolist():
            candidate_index = int(candidate_indices[position])
            projection_index = int(projection_indices[position])
            edge, was_gated = _edge(
                candidates[candidate_index], projections[projection_index], config
            )
            gated[candidate_index, projection_index] = was_gated
            feasible[candidate_index, projection_index] = edge is not None
            if edge is not None:
                mahalanobis_sq[candidate_index, projection_index] = edge.mahalanobis_sq
    except np.linalg.LinAlgError:
        # This path is not expected for validated inputs.  It preserves the
        # scalar contract pair by pair and deliberately does not regularize.
        for candidate_index, projection_index in zip(
                candidate_indices.tolist(), projection_indices.tolist()):
            edge, was_gated = _edge(
                candidates[candidate_index], projections[projection_index], config
            )
            gated[candidate_index, projection_index] = was_gated
            if edge is not None:
                feasible[candidate_index, projection_index] = True
                mahalanobis_sq[candidate_index, projection_index] = edge.mahalanobis_sq
    return residuals, mahalanobis_sq, feasible, gated


def associate_keypoints(candidates: Sequence[KeypointCandidate],
                        projections: Sequence[ModelProjection],
                        config: AssociationConfig = AssociationConfig()) -> AssociationResult:
    """Solve rejectable one-to-one association with batched edge evaluation.

    Measurement covariance is strictly positive definite; optional propagated
    prediction covariance may be zero or rank deficient but must be positive
    semidefinite.  Consequently every covariance solved here remains positive
    definite without jitter.
    """
    candidates = tuple(sorted(candidates, key=lambda item: item.candidate_id))
    projections = tuple(sorted(projections, key=lambda item: item.model_id))
    candidate_ids = [item.candidate_id for item in candidates]
    model_ids = [item.model_id for item in projections]
    if len(candidate_ids) != len(set(candidate_ids)):
        raise ValueError("candidate_id values must be unique")
    if len(model_ids) != len(set(model_ids)):
        raise ValueError("model_id values must be unique")

    groups_by_key: dict[tuple[str, int], list[int]] = {}
    for candidate_index, candidate in enumerate(candidates):
        key = (("candidate", candidate.candidate_id)
               if candidate.duplicate_group_id is None
               else ("duplicate", candidate.duplicate_group_id))
        groups_by_key.setdefault(key, []).append(candidate_index)
    group_keys = sorted(groups_by_key)
    groups = [np.asarray(groups_by_key[key], dtype=np.int64) for key in group_keys]
    group_count = len(groups)
    model_count = len(projections)
    if group_count == 0 and model_count == 0:
        return AssociationResult((), (), (), 0.0, 0, 0)

    residuals, mahalanobis_sq, feasible, gated = _batched_edge_arrays(
        candidates, projections, config
    )
    feasible_edge_count = int(np.count_nonzero(feasible))
    gated_edge_count = int(np.count_nonzero(gated))
    outlier_costs = np.array([
        _outlier_cost(candidate, config) for candidate in candidates
    ], dtype=np.float64)

    if candidates and projections:
        identity_probability = np.stack([
            candidate.identity_probability for candidate in candidates
        ])[:, model_ids]
        clipped_identity = np.clip(
            identity_probability,
            config.probability_floor,
            1.0 - config.probability_floor,
        )
        identity_cost = -config.identity_nll_weight * np.log(clipped_identity)
        kind_probability = np.fromiter(
            (candidate.kind_probability[candidate.kind_index]
             for candidate in candidates),
            dtype=np.float64,
            count=len(candidates),
        )
        kind_cost = -config.kind_nll_weight * np.log(np.clip(
            kind_probability,
            config.probability_floor,
            1.0 - config.probability_floor,
        ))
        confidence = np.fromiter(
            (candidate.detector_confidence for candidate in candidates),
            dtype=np.float64,
            count=len(candidates),
        )
        existence_cost = -config.existence_nll_weight * np.log(np.clip(
            confidence,
            config.probability_floor,
            1.0 - config.probability_floor,
        ))
        matched_discrete_costs = identity_cost + kind_cost[:, None]
        matched_discrete_costs = matched_discrete_costs + existence_cost[:, None]
        edge_costs = 0.5 * mahalanobis_sq + matched_discrete_costs
        deltas = edge_costs - outlier_costs[:, None]
    else:
        edge_costs = np.empty((len(candidates), len(projections)), dtype=np.float64)
        deltas = edge_costs.copy()

    size = group_count + model_count
    matrix = np.full((size, size), config.forbidden_cost, dtype=np.float64)
    edges: dict[tuple[int, int], tuple[KeypointCandidate, _Edge]] = {}
    for group_index, candidate_indices in enumerate(groups):
        if model_count:
            if len(candidate_indices) == 1:
                singleton_index = int(candidate_indices[0])
                winners = (
                    (model_index, singleton_index)
                    for model_index in np.flatnonzero(feasible[singleton_index]).tolist()
                )
            else:
                group_feasible = feasible[candidate_indices]
                group_deltas = np.where(
                    group_feasible, deltas[candidate_indices], math.inf
                )
                best_within_group = np.argmin(group_deltas, axis=0)
                winners = (
                    (model_index,
                     int(candidate_indices[best_within_group[model_index]]))
                    for model_index in np.flatnonzero(
                        np.any(group_feasible, axis=0)
                    ).tolist()
                )
            for model_index, candidate_index in winners:
                edge = _Edge(
                    cost=float(edge_costs[candidate_index, model_index]),
                    mahalanobis_sq=float(mahalanobis_sq[candidate_index, model_index]),
                    residual=(
                        float(residuals[candidate_index, model_index, 0]),
                        float(residuals[candidate_index, model_index, 1]),
                    ),
                )
                matrix[group_index, model_index] = float(
                    deltas[candidate_index, model_index]
                )
                edges[(group_index, model_index)] = (
                    candidates[candidate_index], edge
                )
        matrix[group_index, model_count + group_index] = 0.0

    for model_index, projection in enumerate(projections):
        matrix[group_count + model_index, model_index] = (
            config.miss_cost if projection.visible else 0.0
        )
    if group_count and model_count:
        matrix[group_count:, model_count:] = 0.0

    row_ind, col_ind = linear_sum_assignment(matrix)
    selected: list[AssociationMatch] = []
    assignment_cost = 0.0
    for row, col in zip(row_ind.tolist(), col_ind.tolist()):
        assignment_cost += float(matrix[row, col])
        if row < group_count and col < model_count and (row, col) in edges:
            candidate, edge = edges[(row, col)]
            selected.append(AssociationMatch(
                candidate_id=candidate.candidate_id,
                model_id=projections[col].model_id,
                duplicate_group_id=candidate.duplicate_group_id,
                mahalanobis_sq=edge.mahalanobis_sq,
                residual_full_px=edge.residual,
                edge_cost=edge.cost,
            ))
    selected.sort(key=lambda item: (item.model_id, item.candidate_id))
    matched_candidates = {item.candidate_id for item in selected}
    matched_models = {item.model_id for item in selected}
    outliers = tuple(item.candidate_id for item in candidates
                     if item.candidate_id not in matched_candidates)
    missed = tuple(item.model_id for item in projections
                   if item.visible and item.model_id not in matched_models)
    return AssociationResult(
        matches=tuple(selected),
        outlier_candidate_ids=outliers,
        missed_model_ids=missed,
        total_cost=float(sum(outlier_costs.tolist()) + assignment_cost),
        feasible_edge_count=feasible_edge_count,
        gated_edge_count=gated_edge_count,
    )


def association_discrete_cost(candidates: Sequence[KeypointCandidate],
                              projections: Sequence[ModelProjection],
                              result: AssociationResult,
                              config: AssociationConfig = AssociationConfig()) -> float:
    """返回不重复计算像素残差的匹配/外点/漏检离散代价。"""
    candidates_by_id = {candidate.candidate_id: candidate for candidate in candidates}
    projections_by_id = {projection.model_id: projection for projection in projections}
    if len(candidates_by_id) != len(candidates):
        raise ValueError("candidate_id values must be unique")
    if len(projections_by_id) != len(projections):
        raise ValueError("model_id values must be unique")
    matched_candidate_ids = {match.candidate_id for match in result.matches}
    matched_model_ids = {match.model_id for match in result.matches}
    if matched_candidate_ids | set(result.outlier_candidate_ids) != set(candidates_by_id):
        raise ValueError("association must partition every candidate into match or outlier")
    visible_model_ids = {model_id for model_id, projection in projections_by_id.items()
                         if projection.visible}
    if matched_model_ids | set(result.missed_model_ids) != visible_model_ids:
        raise ValueError("association must partition every visible model into match or miss")

    total = 0.0
    for match in result.matches:
        candidate = candidates_by_id.get(match.candidate_id)
        projection = projections_by_id.get(match.model_id)
        if candidate is None or projection is None or not projection.visible:
            raise ValueError("association references a missing or invisible item")
        if candidate.kind is not model_kind(match.model_id):
            raise ValueError("association contains a cross-type match")
        if candidate.hard_identity is not None and candidate.hard_identity != match.model_id:
            raise ValueError("association violates a hard identity")
        total += _matched_discrete_cost(candidate, match.model_id, config)
    total += sum(_outlier_cost(candidates_by_id[candidate_id], config)
                 for candidate_id in result.outlier_candidate_ids)
    total += config.miss_cost * len(result.missed_model_ids)
    return float(total)
