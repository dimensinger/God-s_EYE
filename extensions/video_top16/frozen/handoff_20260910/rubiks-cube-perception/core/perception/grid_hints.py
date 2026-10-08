"""Deterministic current-pose proposals for trusted internal cube grid seams.

This module never receives ground truth, an evaluation facelet set, or a target
failure ID.  It proposes shared cell boundaries from the current pose and keeps
only geometry and current-mask-supported image strips for local image search.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from functools import lru_cache
import math
from numbers import Integral

import cv2
import numpy as np

from core.pose.edge_observations import (
    BodyPoint,
    LayerRole,
    body_points_and_angle_derivatives,
)
from core.pose.hypotheses import PoseState
from core.pose.refinement import CameraModel, project_body_points
from core.utils.cube_model import BASE_POSITIONS, BASE_UV_AXES

from .local_refine import LineSearchHint


@dataclass(frozen=True)
class GridHintConfig:
    max_edges: int = 16
    search_half_width_px: int = 3
    minimum_projected_length_px: float = 12.0
    minimum_facing_cosine: float = 0.03
    minimum_mask_probability: float = 0.6

    def __post_init__(self):
        if (isinstance(self.max_edges, bool) or not isinstance(self.max_edges, Integral)
                or not 1 <= int(self.max_edges) <= 16):
            raise ValueError("max_edges must be an integer in [1,16]")
        if (isinstance(self.search_half_width_px, bool)
                or not isinstance(self.search_half_width_px, Integral)
                or int(self.search_half_width_px) not in (3, 8)):
            raise ValueError("search_half_width_px must be 3 or 8")
        for name in ("minimum_projected_length_px", "minimum_facing_cosine",
                     "minimum_mask_probability"):
            value = float(getattr(self, name))
            if not math.isfinite(value):
                raise ValueError(f"{name} must be finite")
        if self.minimum_projected_length_px <= 0.0:
            raise ValueError("minimum_projected_length_px must be positive")
        if not 0.0 <= self.minimum_facing_cosine < 1.0:
            raise ValueError("minimum_facing_cosine must be in [0,1)")
        if not 0.0 < self.minimum_mask_probability <= 1.0:
            raise ValueError("minimum_mask_probability must be in (0,1]")
        object.__setattr__(self, "max_edges", int(self.max_edges))
        object.__setattr__(self, "search_half_width_px", int(self.search_half_width_px))


@dataclass(frozen=True)
class GridHintResult:
    status: str
    hints: tuple[LineSearchHint, ...]
    shared_edges_considered: int
    geometry_candidates: int
    rejection_counts: tuple[tuple[str, int], ...]
    selected_edge_ids: tuple[int, ...]
    selected_face_ids: tuple[int, ...]
    selected_layer_roles: tuple[str, ...]
    selected_normal_bins: tuple[int, ...]


@dataclass(frozen=True)
class _BaseSharedEdge:
    edge_id: int
    face_id: int
    first_facelet_id: int
    second_facelet_id: int
    endpoints_base_xyz_model: np.ndarray
    normal_base_model: np.ndarray


@dataclass(frozen=True)
class _Candidate:
    hint: LineSearchHint
    face_id: int
    layer_role: LayerRole
    normal_bin: int
    facing_cosine: float
    mask_minimum: float
    projected_length_px: float


def _base_shared_edges() -> tuple[_BaseSharedEdge, ...]:
    result = []
    for face_id in range(6):
        start = 9 * face_id
        u_axis, v_axis = BASE_UV_AXES[start]
        normal = np.cross(u_axis, v_axis)
        normal /= np.linalg.norm(normal)
        local_edge = 0
        # Adjacent rows share a line parallel to the face's column axis.
        for row in range(2):
            for column in range(3):
                first = start + row * 3 + column
                second = first + 3
                midpoint = 0.5 * (BASE_POSITIONS[first] + BASE_POSITIONS[second])
                endpoints = np.stack((midpoint - 0.5 * v_axis,
                                      midpoint + 0.5 * v_axis))
                result.append(_BaseSharedEdge(
                    face_id * 12 + local_edge, face_id, first, second,
                    endpoints, normal.copy(),
                ))
                local_edge += 1
        # Adjacent columns share a line parallel to the face's row axis.
        for row in range(3):
            for column in range(2):
                first = start + row * 3 + column
                second = first + 1
                midpoint = 0.5 * (BASE_POSITIONS[first] + BASE_POSITIONS[second])
                endpoints = np.stack((midpoint - 0.5 * u_axis,
                                      midpoint + 0.5 * u_axis))
                result.append(_BaseSharedEdge(
                    face_id * 12 + local_edge, face_id, first, second,
                    endpoints, normal.copy(),
                ))
                local_edge += 1
    return tuple(result)


BASE_SHARED_GRID_EDGES = _base_shared_edges()


def _layer_role(point: np.ndarray, axis: str) -> LayerRole:
    coordinate = float(point[{"x": 0, "y": 1, "z": 2}[axis]])
    if coordinate > 0.5:
        return LayerRole.POSITIVE
    if coordinate < -0.5:
        return LayerRole.NEGATIVE
    return LayerRole.STATIC


@lru_cache(maxsize=3)
def _axis_edge_bank(axis: str):
    if axis not in ("x", "y", "z"):
        raise ValueError("axis must be x, y, or z")
    edges = []
    roles = []
    for base_edge in BASE_SHARED_GRID_EDGES:
        first_role = _layer_role(
            BASE_POSITIONS[base_edge.first_facelet_id], axis
        )
        second_role = _layer_role(
            BASE_POSITIONS[base_edge.second_facelet_id], axis
        )
        if first_role is second_role:
            edges.append(base_edge)
            roles.append(first_role)
    endpoint_bodies = tuple(
        BodyPoint(point, role)
        for base_edge, role in zip(edges, roles)
        for point in base_edge.endpoints_base_xyz_model
    )
    midpoint_bodies = tuple(
        BodyPoint(np.mean(base_edge.endpoints_base_xyz_model, axis=0), role)
        for base_edge, role in zip(edges, roles)
    )
    normal_bodies = tuple(
        BodyPoint(base_edge.normal_base_model, role)
        for base_edge, role in zip(edges, roles)
    )
    return tuple(edges), tuple(roles), endpoint_bodies, midpoint_bodies, normal_bodies


def _mask_strip_minima(mask: np.ndarray, endpoints: np.ndarray,
                       search_half_width: int) -> np.ndarray:
    if len(endpoints) == 0:
        return np.empty(0, dtype=np.float64)
    delta = endpoints[:, 1] - endpoints[:, 0]
    length = np.linalg.norm(delta, axis=1)
    normals = np.column_stack((-delta[:, 1], delta[:, 0])) / length[:, None]
    fractions = np.array([0.25, 0.5, 0.75], dtype=np.float64)
    centers = ((1.0 - fractions[None, :, None]) * endpoints[:, None, 0]
               + fractions[None, :, None] * endpoints[:, None, 1])
    shifts = np.arange(-search_half_width - 1, search_half_width + 2,
                       dtype=np.float64)
    positions = (centers[:, :, None, :]
                 + normals[:, None, None, :] * shifts[None, None, :, None])
    rows = len(endpoints) * 3
    columns = len(shifts)
    sampled = cv2.remap(
        mask, positions[..., 0].reshape(rows, columns).astype(np.float32),
        positions[..., 1].reshape(rows, columns).astype(np.float32), cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT, borderValue=float("nan"),
    )
    sampled = sampled.reshape(len(endpoints), 3, columns)
    finite = (np.isfinite(sampled).all(axis=(1, 2))
              & (sampled >= 0.0).all(axis=(1, 2))
              & (sampled <= 1.0).all(axis=(1, 2)))
    minimum = np.full(len(endpoints), np.nan, dtype=np.float64)
    minimum[finite] = np.min(sampled[finite], axis=(1, 2))
    return minimum


def _normal_bin(normal: np.ndarray) -> int:
    angle = math.atan2(float(normal[1]), float(normal[0])) % math.pi
    return min(3, int(math.floor(4.0 * angle / math.pi)))


def _select_with_coverage(candidates: list[_Candidate], maximum: int
                          ) -> tuple[_Candidate, ...]:
    remaining = list(candidates)
    selected = []
    covered_faces: set[int] = set()
    covered_face_roles: set[tuple[int, LayerRole]] = set()
    covered_bins: set[int] = set()
    while remaining and len(selected) < maximum:
        best = max(remaining, key=lambda candidate: (
            int(candidate.face_id not in covered_faces),
            int((candidate.face_id, candidate.layer_role) not in covered_face_roles),
            int(candidate.normal_bin not in covered_bins),
            candidate.mask_minimum,
            candidate.facing_cosine,
            candidate.projected_length_px,
            -candidate.hint.edge_id,
        ))
        remaining.remove(best)
        selected.append(best)
        covered_faces.add(best.face_id)
        covered_face_roles.add((best.face_id, best.layer_role))
        covered_bins.add(best.normal_bin)
    return tuple(selected)


def generate_grid_line_search_hints(
        state: PoseState,
        camera: CameraModel,
        visible_probability,
        config: GridHintConfig = GridHintConfig(),
        ) -> GridHintResult:
    """Propose at most 16 current-pose grid seams without access to GT."""
    if not isinstance(state, PoseState):
        raise TypeError("state must be a PoseState")
    if not isinstance(camera, CameraModel):
        raise TypeError("camera must be a CameraModel")
    if not isinstance(config, GridHintConfig):
        raise TypeError("config must be a GridHintConfig")
    if visible_probability is None:
        return GridHintResult(
            "NO_CURRENT_VISIBLE_MASK", (), len(BASE_SHARED_GRID_EDGES), 0,
            (("NO_CURRENT_VISIBLE_MASK", 1),), (), (), (), (),
        )
    mask = np.asarray(visible_probability, dtype=np.float32)
    if mask.ndim != 2 or mask.shape[0] <= 0 or mask.shape[1] <= 0:
        raise ValueError("visible_probability must be a nonempty HxW array")
    rejection = Counter()
    candidates = []
    (eligible_edges, eligible_roles, endpoint_bodies,
     midpoint_bodies, normal_bodies) = _axis_edge_bank(state.axis)
    rejection["CROSS_LAYER_BOUNDARY"] = (
        len(BASE_SHARED_GRID_EDGES) - len(eligible_edges)
    )
    dynamic_endpoints, _ = body_points_and_angle_derivatives(
        state, endpoint_bodies
    )
    dynamic_endpoints = dynamic_endpoints.reshape(-1, 2, 3)
    dynamic_midpoints, _ = body_points_and_angle_derivatives(state, midpoint_bodies)
    dynamic_normals, _ = body_points_and_angle_derivatives(state, normal_bodies)
    camera_endpoints = np.einsum(
        "nij,kj->nik", dynamic_endpoints, state.rotation
    ) + state.translation
    camera_midpoints = dynamic_midpoints @ state.rotation.T + state.translation
    camera_normals = dynamic_normals @ state.rotation.T
    view_lengths = np.linalg.norm(camera_midpoints, axis=1)
    views = np.zeros_like(camera_midpoints)
    nonzero_view = view_lengths > 0.0
    views[nonzero_view] = -camera_midpoints[nonzero_view] / view_lengths[nonzero_view, None]
    facing_values = np.einsum("ni,ni->n", camera_normals, views)

    geometry_indices = []
    for index in range(len(eligible_edges)):
        if (not nonzero_view[index]
                or np.any(camera_endpoints[index, :, 2] <= 1e-6)
                or camera_midpoints[index, 2] <= 1e-6):
            rejection["NONPOSITIVE_DEPTH"] += 1
            continue
        if facing_values[index] <= config.minimum_facing_cosine:
            rejection["BACK_OR_GRAZING_FACE"] += 1
            continue
        geometry_indices.append(index)

    projected = project_body_points(
        state,
        tuple(endpoint_bodies[2 * index + offset]
              for index in geometry_indices for offset in (0, 1)),
        camera,
    ).reshape(-1, 2, 2)
    projected_deltas = projected[:, 1] - projected[:, 0]
    projected_lengths = np.linalg.norm(projected_deltas, axis=1)
    length_indices = []
    for local_index, edge_index in enumerate(geometry_indices):
        if (not math.isfinite(float(projected_lengths[local_index]))
                or projected_lengths[local_index] < config.minimum_projected_length_px):
            rejection["PROJECTED_EDGE_TOO_SHORT"] += 1
            continue
        length_indices.append(local_index)

    strip_endpoints = projected[length_indices]
    mask_minima = _mask_strip_minima(
        mask, strip_endpoints, config.search_half_width_px
    )
    for strip_index, local_index in enumerate(length_indices):
        edge_index = geometry_indices[local_index]
        base_edge = eligible_edges[edge_index]
        role = eligible_roles[edge_index]
        endpoints_px = projected[local_index]
        delta = projected_deltas[local_index]
        length = float(projected_lengths[local_index])
        mask_minimum = float(mask_minima[strip_index])
        if not math.isfinite(mask_minimum):
            rejection["SEARCH_STRIP_OUTSIDE_IMAGE_OR_MASK_UNKNOWN"] += 1
            continue
        if mask_minimum < config.minimum_mask_probability:
            rejection["SEARCH_STRIP_MASK_UNTRUSTED"] += 1
            continue
        image_normal = np.array([-delta[1], delta[0]], dtype=np.float64) / length
        hint = LineSearchHint(
            edge_id=base_edge.edge_id,
            endpoints_full_px=endpoints_px,
            endpoints_base_xyz_model=base_edge.endpoints_base_xyz_model,
            layer_role=role.value,
            edge_kind="dark_seam",
            polarity=0,
        )
        candidates.append(_Candidate(
            hint, base_edge.face_id, role, _normal_bin(image_normal),
            float(facing_values[edge_index]),
            mask_minimum, length,
        ))

    selected = _select_with_coverage(candidates, config.max_edges)
    status = "OK" if selected else "NO_TRUSTED_GRID_HINT"
    return GridHintResult(
        status=status,
        hints=tuple(candidate.hint for candidate in selected),
        shared_edges_considered=len(BASE_SHARED_GRID_EDGES),
        geometry_candidates=len(candidates),
        rejection_counts=tuple(sorted((key, int(value)) for key, value in rejection.items())),
        selected_edge_ids=tuple(candidate.hint.edge_id for candidate in selected),
        selected_face_ids=tuple(candidate.face_id for candidate in selected),
        selected_layer_roles=tuple(candidate.layer_role.value for candidate in selected),
        selected_normal_bins=tuple(candidate.normal_bin for candidate in selected),
    )


__all__ = [
    "BASE_SHARED_GRID_EDGES",
    "GridHintConfig",
    "GridHintResult",
    "generate_grid_line_search_hints",
]
