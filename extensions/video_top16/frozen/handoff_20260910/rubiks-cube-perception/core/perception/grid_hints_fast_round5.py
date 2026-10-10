"""Equivalent round-5 grid hints with deferred allocation and reused geometry.

The reference implementation remains in grid_hints. This adapter keeps its
filtering, mask samples, floating-point projection expression and coverage sort.
Only the selected hints undergo array copying/validation into LineSearchHint.
"""
from collections import Counter
from dataclasses import dataclass
import math

import numpy as np

from . import grid_hints as reference
from .local_refine import LineSearchHint
from core.pose.edge_observations import body_points_and_angle_derivatives
from core.pose.hypotheses import PoseState
from core.pose.refinement import CameraModel, _project_camera_points


@dataclass(frozen=True)
class _DeferredHint:
    edge_id: int
    endpoints_full_px: np.ndarray
    endpoints_base_xyz_model: np.ndarray
    layer_role: str


def generate_grid_line_search_hints_fast(state, camera, visible_probability,
                                        config=reference.GridHintConfig()):
    if not isinstance(state, PoseState):
        raise TypeError("state must be a PoseState")
    if not isinstance(camera, CameraModel):
        raise TypeError("camera must be a CameraModel")
    if not isinstance(config, reference.GridHintConfig):
        raise TypeError("config must be a GridHintConfig")
    if visible_probability is None:
        return reference.GridHintResult("NO_CURRENT_VISIBLE_MASK", (),
            len(reference.BASE_SHARED_GRID_EDGES), 0,
            (("NO_CURRENT_VISIBLE_MASK", 1),), (), (), (), ())
    mask = np.asarray(visible_probability, dtype=np.float32)
    if mask.ndim != 2 or mask.shape[0] <= 0 or mask.shape[1] <= 0:
        raise ValueError("visible_probability must be a nonempty HxW array")
    rejection, candidates = Counter(), []
    edges, roles, endpoint_bodies, midpoint_bodies, normal_bodies = reference._axis_edge_bank(state.axis)
    rejection["CROSS_LAYER_BOUNDARY"] = len(reference.BASE_SHARED_GRID_EDGES) - len(edges)
    dynamic_endpoints, _ = body_points_and_angle_derivatives(state, endpoint_bodies)
    dynamic_endpoints = dynamic_endpoints.reshape(-1, 2, 3)
    dynamic_midpoints, _ = body_points_and_angle_derivatives(state, midpoint_bodies)
    dynamic_normals, _ = body_points_and_angle_derivatives(state, normal_bodies)
    camera_endpoints = np.einsum("nij,kj->nik", dynamic_endpoints, state.rotation) + state.translation
    camera_midpoints = dynamic_midpoints @ state.rotation.T + state.translation
    camera_normals = dynamic_normals @ state.rotation.T
    view_lengths = np.linalg.norm(camera_midpoints, axis=1)
    views = np.zeros_like(camera_midpoints)
    nonzero_view = view_lengths > 0.
    views[nonzero_view] = -camera_midpoints[nonzero_view] / view_lengths[nonzero_view, None]
    facing_values = np.einsum("ni,ni->n", camera_normals, views)
    geometry_indices = []
    for index in range(len(edges)):
        if (not nonzero_view[index] or np.any(camera_endpoints[index, :, 2] <= 1e-6)
                or camera_midpoints[index, 2] <= 1e-6):
            rejection["NONPOSITIVE_DEPTH"] += 1
            continue
        if facing_values[index] <= config.minimum_facing_cosine:
            rejection["BACK_OR_GRAZING_FACE"] += 1
            continue
        geometry_indices.append(index)
    # Preserve the exact project_body_points projection expression. Reusing the
    # einsum-based camera_endpoints above instead would change rounding order.
    points = dynamic_endpoints[geometry_indices].reshape(-1, 3)
    projected, _ = _project_camera_points(points @ state.rotation.T + state.translation,
                                           camera, compute_jacobian=False)
    projected = projected.reshape(-1, 2, 2)
    deltas = projected[:, 1] - projected[:, 0]
    lengths = np.linalg.norm(deltas, axis=1)
    length_indices = []
    for local_index, edge_index in enumerate(geometry_indices):
        if not math.isfinite(float(lengths[local_index])) or lengths[local_index] < config.minimum_projected_length_px:
            rejection["PROJECTED_EDGE_TOO_SHORT"] += 1
            continue
        length_indices.append(local_index)
    mask_minima = reference._mask_strip_minima(mask, projected[length_indices], config.search_half_width_px)
    for strip_index, local_index in enumerate(length_indices):
        edge_index = geometry_indices[local_index]
        edge, role = edges[edge_index], roles[edge_index]
        endpoints = projected[local_index]
        delta, length = deltas[local_index], float(lengths[local_index])
        mask_minimum = float(mask_minima[strip_index])
        if not math.isfinite(mask_minimum):
            rejection["SEARCH_STRIP_OUTSIDE_IMAGE_OR_MASK_UNKNOWN"] += 1
            continue
        if mask_minimum < config.minimum_mask_probability:
            rejection["SEARCH_STRIP_MASK_UNTRUSTED"] += 1
            continue
        normal = np.array([-delta[1], delta[0]], dtype=np.float64) / length
        pending = _DeferredHint(edge.edge_id, endpoints, edge.endpoints_base_xyz_model, role.value)
        candidates.append(reference._Candidate(pending, edge.face_id, role,
            reference._normal_bin(normal), float(facing_values[edge_index]), mask_minimum, length))
    selected = reference._select_with_coverage(candidates, config.max_edges)
    hints = tuple(LineSearchHint(edge_id=c.hint.edge_id,
        endpoints_full_px=c.hint.endpoints_full_px,
        endpoints_base_xyz_model=c.hint.endpoints_base_xyz_model,
        layer_role=c.hint.layer_role, edge_kind="dark_seam", polarity=0) for c in selected)
    return reference.GridHintResult("OK" if selected else "NO_TRUSTED_GRID_HINT", hints,
        len(reference.BASE_SHARED_GRID_EDGES), len(candidates),
        tuple(sorted((key, int(value)) for key, value in rejection.items())),
        tuple(c.hint.edge_id for c in selected), tuple(c.face_id for c in selected),
        tuple(c.layer_role.value for c in selected), tuple(c.normal_bin for c in selected))
