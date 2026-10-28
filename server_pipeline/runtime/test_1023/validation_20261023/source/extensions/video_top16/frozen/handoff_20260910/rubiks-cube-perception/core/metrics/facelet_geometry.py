"""Analytic pinhole projection for the 54 physical Rubik facelets.

This module shares the production cube's slot layout and turn convention, but
uses the complete 1 x 1 surface cell (half extent 0.5), while
``core.utils.cube_model.get_facelet_polygon_3d`` uses a 0.45 half extent to stay
away from black seams when sampling colour.

The discrete state and the in-progress turn are separate:

* ``physical_to_slot[p]`` is the settled slot occupied by physical facelet p.
* one optional x/y/z outer-layer pair is then rotated continuously, with the
  same sign convention as ``cube_model.facelet_positions_with_morphology``.

Projection is analytic for a zero-distortion pinhole camera.  Every quadrilateral
is split into triangles, clipped to the continuous image rectangle, and clipped
against nearer projected triangles using the fact that inverse depth is affine
in image coordinates.  No raster grid decides whether a positive-area sliver is
visible.  The returned areas are float64 analytic measurements, not certified
interval bounds; callers must not present a threshold-near value as a rigorous
pass without a separate error-bound backend.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import math
from numbers import Integral
from typing import Dict, Iterable, Mapping, Optional, Sequence, Tuple

import numpy as np

from core.engine.move_tables import MOVES
from core.metrics.facelet_iou import MetricDecision
from core.utils.cube_model import (
    BASE_POSITIONS as PRODUCTION_BASE_POSITIONS,
    BASE_UV_AXES as PRODUCTION_BASE_UV_AXES,
    FACELET_TO_FACE,
    FACE_NORMALS,
)


FACELET_COUNT = 54
MODEL_HALF_EDGE = 1.5
FULL_FACELET_HALF_EXTENT = 0.5
AREA_PRECISION_STATUS = "FLOAT64_ANALYTIC_UNCERTIFIED"


class GeometryRenderStatus(str, Enum):
    OK = "OK"
    INVALID_INPUT = "INVALID_INPUT"
    UNSUPPORTED_DISTORTION = "UNSUPPORTED_DISTORTION"
    NEAR_PLANE_INTERSECTION = "NEAR_PLANE_INTERSECTION"
    NUMERIC_INDETERMINATE = "NUMERIC_INDETERMINATE"


@dataclass(frozen=True)
class FaceletGeometryBatch:
    """Full-boundary geometry indexed by stable physical ID."""

    physical_to_slot: Tuple[int, ...]
    centers_model: np.ndarray  # (54, 3)
    normals_model: np.ndarray  # (54, 3)
    corners_model: np.ndarray  # (54, 4, 3)


@dataclass(frozen=True)
class ProjectedFaceletRegion:
    """Disjoint convex pieces of one depth-resolved facelet region."""

    physical_id: int
    slot_id: int
    polygons_xy: Tuple[np.ndarray, ...]
    area_px2: float
    unoccluded_area_px2: float
    center_camera: np.ndarray
    normal_camera: np.ndarray
    view_angle_deg: float
    area_precision_status: str = AREA_PRECISION_STATUS

    @property
    def is_visible(self) -> bool:
        # Deliberately no pixel-area threshold: a positive sub-pixel fragment is
        # still a member of I_gt.
        return self.area_px2 > 0.0


@dataclass(frozen=True)
class FaceletRenderResult:
    status: GeometryRenderStatus
    message: str
    image_size: Tuple[int, int]
    regions_by_physical_id: Mapping[int, ProjectedFaceletRegion]
    visible_physical_ids: Tuple[int, ...]
    geometry: FaceletGeometryBatch
    support_scope: str


@dataclass(frozen=True)
class PolygonIoUMeasurement:
    intersection_area_px2: float
    union_area_px2: Optional[float]
    iou: Optional[float]
    precision_status: str
    threshold_decision: MetricDecision


def _build_base_normals() -> np.ndarray:
    return np.stack(
        [FACE_NORMALS[FACELET_TO_FACE[index]] for index in range(FACELET_COUNT)]
    ).astype(np.float64, copy=False)


BASE_POSITIONS = PRODUCTION_BASE_POSITIONS
BASE_UV_AXES = PRODUCTION_BASE_UV_AXES
BASE_NORMALS = _build_base_normals()


def identity_physical_to_slot() -> Tuple[int, ...]:
    return tuple(range(FACELET_COUNT))


def validate_physical_to_slot(values: Sequence[int]) -> Tuple[int, ...]:
    values = tuple(values)
    if len(values) != FACELET_COUNT:
        raise ValueError("physical_to_slot must contain exactly 54 entries")
    if any(isinstance(value, bool) or not isinstance(value, Integral) for value in values):
        raise TypeError("physical_to_slot entries must be integers")
    result = tuple(int(value) for value in values)
    if set(result) != set(range(FACELET_COUNT)):
        raise ValueError("physical_to_slot must be a bijection of range(54)")
    return result


def _slot_destination_for_move(move: str) -> Tuple[int, ...]:
    if move not in MOVES:
        raise ValueError(f"unsupported face move {move!r}")
    cycles, is_180 = MOVES[move]
    destination = list(range(FACELET_COUNT))
    if is_180:
        for first, second in cycles:
            destination[first] = second
            destination[second] = first
    else:
        for first, second, third, fourth in cycles:
            destination[first] = second
            destination[second] = third
            destination[third] = fourth
            destination[fourth] = first
    return tuple(destination)


def apply_facelet_move(
    physical_to_slot: Sequence[int], move: str
) -> Tuple[int, ...]:
    """Apply one standard move to a stable physical-ID -> slot mapping."""

    current = validate_physical_to_slot(physical_to_slot)
    destination = _slot_destination_for_move(move)
    return tuple(destination[slot] for slot in current)


def apply_facelet_moves(
    physical_to_slot: Sequence[int], moves: Iterable[str]
) -> Tuple[int, ...]:
    result = validate_physical_to_slot(physical_to_slot)
    for move in moves:
        result = apply_facelet_move(result, move)
    return result


def _rotation_matrix(axis: str, angle_rad: float) -> np.ndarray:
    cosine = math.cos(angle_rad)
    sine = math.sin(angle_rad)
    if axis == "x":
        return np.array(
            ((1.0, 0.0, 0.0), (0.0, cosine, -sine), (0.0, sine, cosine)),
            dtype=np.float64,
        )
    if axis == "y":
        return np.array(
            ((cosine, 0.0, sine), (0.0, 1.0, 0.0), (-sine, 0.0, cosine)),
            dtype=np.float64,
        )
    if axis == "z":
        return np.array(
            ((cosine, -sine, 0.0), (sine, cosine, 0.0), (0.0, 0.0, 1.0)),
            dtype=np.float64,
        )
    raise ValueError("active_axis must be 'x', 'y', 'z', or None")


def build_facelet_geometry(
    physical_to_slot: Sequence[int] = tuple(range(FACELET_COUNT)),
    *,
    active_axis: Optional[str] = None,
    positive_layer_angle_deg: float = 0.0,
    negative_layer_angle_deg: float = 0.0,
) -> FaceletGeometryBatch:
    """Build full facelet geometry for a settled state plus one active axis.

    Positive-side layers rotate by ``-positive_layer_angle_deg`` and
    negative-side layers by ``+negative_layer_angle_deg``.  Thus +90 means a
    clockwise F/R/U or B/L/D move as viewed from outside the named face.
    """

    mapping = validate_physical_to_slot(physical_to_slot)
    angles = np.asarray(
        (positive_layer_angle_deg, negative_layer_angle_deg), dtype=np.float64
    )
    if not bool(np.all(np.isfinite(angles))):
        raise ValueError("layer angles must be finite")
    if active_axis is None:
        if bool(np.any(angles != 0.0)):
            raise ValueError("non-zero layer angle requires an active_axis")
    elif active_axis not in ("x", "y", "z"):
        raise ValueError("active_axis must be 'x', 'y', 'z', or None")

    slot_indices = np.asarray(mapping, dtype=np.int64)
    centers = BASE_POSITIONS[slot_indices].copy()
    normals = BASE_NORMALS[slot_indices].copy()
    axes = BASE_UV_AXES[slot_indices].copy()

    if active_axis is not None:
        axis_index = {"x": 0, "y": 1, "z": 2}[active_axis]
        positive = centers[:, axis_index] > 0.5
        negative = centers[:, axis_index] < -0.5
        positive_rotation = _rotation_matrix(
            active_axis, -math.radians(float(positive_layer_angle_deg))
        )
        negative_rotation = _rotation_matrix(
            active_axis, math.radians(float(negative_layer_angle_deg))
        )
        centers[positive] = centers[positive] @ positive_rotation.T
        normals[positive] = normals[positive] @ positive_rotation.T
        axes[positive] = axes[positive] @ positive_rotation.T
        centers[negative] = centers[negative] @ negative_rotation.T
        normals[negative] = normals[negative] @ negative_rotation.T
        axes[negative] = axes[negative] @ negative_rotation.T

    u_axis = axes[:, 0]
    v_axis = axes[:, 1]
    half = FULL_FACELET_HALF_EXTENT
    corners = np.stack(
        (
            centers + half * u_axis + half * v_axis,
            centers - half * u_axis + half * v_axis,
            centers - half * u_axis - half * v_axis,
            centers + half * u_axis - half * v_axis,
        ),
        axis=1,
    )
    return FaceletGeometryBatch(mapping, centers, normals, corners)


def polygon_signed_area(polygon: np.ndarray) -> float:
    polygon = np.asarray(polygon, dtype=np.float64)
    if polygon.ndim != 2 or polygon.shape[1:] != (2,) or len(polygon) < 3:
        return 0.0
    x = polygon[:, 0]
    y = polygon[:, 1]
    return 0.5 * float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))


def polygon_area(polygon: np.ndarray) -> float:
    return abs(polygon_signed_area(polygon))


def _coordinate_tolerance(polygon: np.ndarray) -> float:
    if len(polygon) == 0:
        return 0.0
    return 64.0 * np.finfo(float).eps * max(
        1.0, float(np.max(np.abs(polygon)))
    )


def _area_roundoff_bound(*polygons: np.ndarray) -> float:
    vertex_count = sum(len(polygon) for polygon in polygons)
    coordinate_scale = max(
        (float(np.max(np.abs(polygon))) for polygon in polygons if len(polygon)),
        default=1.0,
    )
    return (
        64.0
        * np.finfo(float).eps
        * max(1, vertex_count)
        * max(1.0, coordinate_scale * coordinate_scale)
    )


def _deduplicate_vertices(polygon: np.ndarray) -> np.ndarray:
    polygon = np.asarray(polygon, dtype=np.float64)
    if len(polygon) == 0:
        return np.empty((0, 2), dtype=np.float64)
    tolerance = _coordinate_tolerance(polygon)
    kept = [polygon[0]]
    for point in polygon[1:]:
        if float(np.linalg.norm(point - kept[-1])) > tolerance:
            kept.append(point)
    if len(kept) > 1 and float(np.linalg.norm(kept[-1] - kept[0])) <= tolerance:
        kept.pop()
    if len(kept) < 3:
        return np.empty((0, 2), dtype=np.float64)
    return np.asarray(kept, dtype=np.float64)


def _ccw(polygon: np.ndarray) -> np.ndarray:
    polygon = _deduplicate_vertices(polygon)
    if len(polygon) < 3:
        return polygon
    signed = polygon_signed_area(polygon)
    if signed < 0.0:
        return polygon[::-1].copy()
    return polygon.copy()


def _clip_halfplane(
    polygon: np.ndarray, coefficients: np.ndarray
) -> np.ndarray:
    """Clip a convex polygon to a*x+b*y+c >= 0."""

    polygon = _deduplicate_vertices(polygon)
    if len(polygon) < 3:
        return np.empty((0, 2), dtype=np.float64)
    if float(np.linalg.norm(coefficients[:2])) == 0.0:
        return _ccw(polygon) if coefficients[2] >= 0.0 else np.empty(
            (0, 2), dtype=np.float64
        )
    result = []
    previous = polygon[-1]
    previous_value = float(
        coefficients[0] * previous[0]
        + coefficients[1] * previous[1]
        + coefficients[2]
    )
    previous_inside = previous_value >= 0.0
    for current in polygon:
        current_value = float(
            coefficients[0] * current[0]
            + coefficients[1] * current[1]
            + coefficients[2]
        )
        current_inside = current_value >= 0.0
        if current_inside != previous_inside:
            denominator = previous_value - current_value
            if denominator != 0.0:
                fraction = previous_value / denominator
                result.append(previous + fraction * (current - previous))
        if current_inside:
            result.append(current)
        previous = current
        previous_value = current_value
        previous_inside = current_inside
    if len(result) < 3:
        return np.empty((0, 2), dtype=np.float64)
    clipped = _deduplicate_vertices(np.asarray(result, dtype=np.float64))
    if len(clipped) < 3 or polygon_area(clipped) <= _area_roundoff_bound(clipped):
        return np.empty((0, 2), dtype=np.float64)
    return _ccw(clipped)


def _clip_image(polygon: np.ndarray, width: int, height: int) -> np.ndarray:
    result = _ccw(polygon)
    for coefficients in (
        np.array((1.0, 0.0, 0.0)),
        np.array((-1.0, 0.0, float(width))),
        np.array((0.0, 1.0, 0.0)),
        np.array((0.0, -1.0, float(height))),
    ):
        result = _clip_halfplane(result, coefficients)
        if len(result) == 0:
            break
    return result


def _convex_intersection(first: np.ndarray, second: np.ndarray) -> np.ndarray:
    result = _ccw(first)
    clip = _ccw(second)
    for index, start in enumerate(clip):
        end = clip[(index + 1) % len(clip)]
        direction = end - start
        coefficients = np.array(
            (-direction[1], direction[0], direction[1] * start[0] - direction[0] * start[1])
        )
        result = _clip_halfplane(result, coefficients)
        if len(result) == 0:
            break
    return result


def _subtract_convex(subject: np.ndarray, clip: np.ndarray) -> Tuple[np.ndarray, ...]:
    """Partition convex ``subject \\ clip`` into disjoint convex polygons."""

    inside_remainder = _ccw(subject)
    # First reduce the clip to its actual positive-area overlap.  Without this
    # step, a polygon touching only an edge can lie in both inclusive
    # half-planes and duplicate the subject during the partition.
    overlap = _convex_intersection(inside_remainder, clip)
    if len(overlap) < 3 or polygon_area(overlap) <= _area_roundoff_bound(
        inside_remainder, clip, overlap
    ):
        return (inside_remainder,)
    clip = _ccw(overlap)
    outside_pieces = []
    for index, start in enumerate(clip):
        if len(inside_remainder) == 0:
            break
        end = clip[(index + 1) % len(clip)]
        direction = end - start
        if float(np.linalg.norm(direction)) <= _coordinate_tolerance(clip):
            continue
        inside_coefficients = np.array(
            (-direction[1], direction[0], direction[1] * start[0] - direction[0] * start[1])
        )
        outside = _clip_halfplane(inside_remainder, -inside_coefficients)
        if len(outside) >= 3 and polygon_area(outside) > _area_roundoff_bound(
            outside
        ):
            outside_pieces.append(outside)
        inside_remainder = _clip_halfplane(inside_remainder, inside_coefficients)
    return tuple(outside_pieces)


@dataclass(frozen=True)
class _ProjectedTriangle:
    physical_id: int
    polygon_xy: np.ndarray
    inverse_depth_coefficients: np.ndarray


def _validate_camera(
    camera_matrix: np.ndarray,
    rotation: np.ndarray,
    translation: np.ndarray,
    image_size: Tuple[int, int],
) -> Tuple[Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]], Optional[str]]:
    try:
        camera = np.asarray(camera_matrix, dtype=np.float64)
        rotation = np.asarray(rotation, dtype=np.float64)
        translation = np.asarray(translation, dtype=np.float64).reshape(-1)
    except (TypeError, ValueError):
        return None, "camera or pose is not numeric"
    if camera.shape != (3, 3) or rotation.shape != (3, 3) or translation.shape != (3,):
        return None, "camera/rotation/translation shape is invalid"
    if not bool(
        np.all(np.isfinite(camera))
        and np.all(np.isfinite(rotation))
        and np.all(np.isfinite(translation))
    ):
        return None, "camera or pose is non-finite"
    if camera[0, 0] <= 0.0 or camera[1, 1] <= 0.0:
        return None, "camera focal lengths must be positive"
    if not np.allclose(camera[2], (0.0, 0.0, 1.0), rtol=0.0, atol=1e-12):
        return None, "camera matrix last row must be [0, 0, 1]"
    if not np.allclose(rotation.T @ rotation, np.eye(3), rtol=0.0, atol=1e-7):
        return None, "rotation must be orthonormal"
    if not math.isclose(float(np.linalg.det(rotation)), 1.0, rel_tol=0.0, abs_tol=1e-7):
        return None, "rotation must be proper"
    if (
        len(image_size) != 2
        or isinstance(image_size[0], bool)
        or isinstance(image_size[1], bool)
        or not isinstance(image_size[0], Integral)
        or not isinstance(image_size[1], Integral)
        or image_size[0] <= 0
        or image_size[1] <= 0
    ):
        return None, "image_size must be positive integer (width, height)"
    return (camera, rotation, translation), None


def _distortion_supported(distortion_coefficients: Optional[np.ndarray]) -> Tuple[bool, str]:
    if distortion_coefficients is None:
        return True, ""
    try:
        distortion = np.asarray(distortion_coefficients, dtype=np.float64).reshape(-1)
    except (TypeError, ValueError):
        return False, "distortion coefficients are not numeric"
    if not bool(np.all(np.isfinite(distortion))):
        return False, "distortion coefficients are non-finite"
    if distortion.size and bool(np.any(distortion != 0.0)):
        return False, "non-zero lens distortion has no certified analytic backend"
    return True, ""


def _empty_render_result(
    status: GeometryRenderStatus,
    message: str,
    image_size: Tuple[int, int],
    geometry: FaceletGeometryBatch,
) -> FaceletRenderResult:
    return FaceletRenderResult(
        status=status,
        message=message,
        image_size=image_size,
        regions_by_physical_id={},
        visible_physical_ids=(),
        geometry=geometry,
        support_scope="PINHOLE_ZERO_DISTORTION_FACELET_SHELL",
    )


def render_facelet_regions(
    geometry: FaceletGeometryBatch,
    *,
    camera_matrix: np.ndarray,
    rotation_model_to_camera: np.ndarray,
    translation_model_to_camera: np.ndarray,
    image_size: Tuple[int, int],
    distortion_coefficients: Optional[np.ndarray] = None,
    near_plane: float = 1e-9,
) -> FaceletRenderResult:
    """Project and depth-resolve all full facelets in a pinhole image.

    ``image_size`` is ``(width, height)`` and the continuous image domain is
    ``[0,width] x [0,height]``.  The shell formed by all 54 full facelet cells is
    opaque.  Internal cubie side walls exposed during a partial turn are outside
    this module's support scope.
    """

    try:
        validated_mapping = validate_physical_to_slot(geometry.physical_to_slot)
        centers_model = np.asarray(geometry.centers_model, dtype=np.float64)
        normals_model = np.asarray(geometry.normals_model, dtype=np.float64)
        corners_model = np.asarray(geometry.corners_model, dtype=np.float64)
    except (AttributeError, TypeError, ValueError):
        return _empty_render_result(
            GeometryRenderStatus.INVALID_INPUT,
            "facelet geometry is malformed",
            image_size,
            geometry,
        )
    if (
        validated_mapping != tuple(geometry.physical_to_slot)
        or centers_model.shape != (FACELET_COUNT, 3)
        or normals_model.shape != (FACELET_COUNT, 3)
        or corners_model.shape != (FACELET_COUNT, 4, 3)
        or not bool(
            np.all(np.isfinite(centers_model))
            and np.all(np.isfinite(normals_model))
            and np.all(np.isfinite(corners_model))
        )
    ):
        return _empty_render_result(
            GeometryRenderStatus.INVALID_INPUT,
            "facelet geometry arrays have invalid shape or values",
            image_size,
            geometry,
        )

    validated, error = _validate_camera(
        camera_matrix,
        rotation_model_to_camera,
        translation_model_to_camera,
        image_size,
    )
    if error is not None:
        return _empty_render_result(
            GeometryRenderStatus.INVALID_INPUT, error, image_size, geometry
        )
    supported, distortion_error = _distortion_supported(distortion_coefficients)
    if not supported:
        status = (
            GeometryRenderStatus.UNSUPPORTED_DISTORTION
            if "non-zero" in distortion_error
            else GeometryRenderStatus.INVALID_INPUT
        )
        return _empty_render_result(status, distortion_error, image_size, geometry)
    try:
        near_plane = float(near_plane)
    except (TypeError, ValueError):
        near_plane = math.nan
    if not math.isfinite(near_plane) or near_plane <= 0.0:
        return _empty_render_result(
            GeometryRenderStatus.INVALID_INPUT,
            "near_plane must be positive and finite",
            image_size,
            geometry,
        )

    camera, rotation, translation = validated
    width, height = int(image_size[0]), int(image_size[1])
    corners_camera = corners_model @ rotation.T + translation
    centers_camera = centers_model @ rotation.T + translation
    normals_camera = normals_model @ rotation.T
    if bool(np.any(corners_camera[:, :, 2] <= near_plane)):
        return _empty_render_result(
            GeometryRenderStatus.NEAR_PLANE_INTERSECTION,
            "at least one facelet reaches or crosses the near plane",
            image_size,
            geometry,
        )

    triangles = []
    triangle_indices = ((0, 1, 2), (0, 2, 3))
    for physical_id in range(FACELET_COUNT):
        for indices in triangle_indices:
            points_camera = corners_camera[physical_id, list(indices)]
            homogeneous = points_camera @ camera.T
            projected = homogeneous[:, :2] / homogeneous[:, 2:3]
            if not bool(np.all(np.isfinite(projected))):
                return _empty_render_result(
                    GeometryRenderStatus.NUMERIC_INDETERMINATE,
                    f"non-finite projection for physical facelet {physical_id}",
                    image_size,
                    geometry,
                )
            if polygon_area(projected) <= 0.0:
                continue
            coefficient_matrix = np.column_stack(
                (projected[:, 0], projected[:, 1], np.ones(3))
            )
            try:
                inverse_depth = np.linalg.solve(
                    coefficient_matrix, 1.0 / points_camera[:, 2]
                )
            except np.linalg.LinAlgError:
                return _empty_render_result(
                    GeometryRenderStatus.NUMERIC_INDETERMINATE,
                    f"inverse-depth plane is singular for facelet {physical_id}",
                    image_size,
                    geometry,
                )
            clipped = _clip_image(projected, width, height)
            if len(clipped) >= 3 and polygon_area(clipped) > 0.0:
                triangles.append(
                    _ProjectedTriangle(physical_id, clipped, inverse_depth)
                )

    regions: Dict[int, ProjectedFaceletRegion] = {}
    for physical_id in range(FACELET_COUNT):
        center_camera = centers_camera[physical_id]
        center_length = float(np.linalg.norm(center_camera))
        if center_length <= 0.0 or not math.isfinite(center_length):
            return _empty_render_result(
                GeometryRenderStatus.NUMERIC_INDETERMINATE,
                f"invalid camera-space center for facelet {physical_id}",
                image_size,
                geometry,
            )
        view = -center_camera / center_length
        facing_cosine = float(np.dot(normals_camera[physical_id], view))
        if facing_cosine <= 0.0:
            continue

        target_triangles = [
            triangle for triangle in triangles if triangle.physical_id == physical_id
        ]
        visible_pieces = []
        unoccluded_area = sum(
            polygon_area(triangle.polygon_xy) for triangle in target_triangles
        )
        for target in target_triangles:
            pieces = (target.polygon_xy,)
            for occluder in triangles:
                if occluder.physical_id == physical_id or not pieces:
                    continue
                depth_difference = (
                    occluder.inverse_depth_coefficients
                    - target.inverse_depth_coefficients
                )
                coefficient_scale = max(
                    1.0,
                    float(np.linalg.norm(occluder.inverse_depth_coefficients)),
                    float(np.linalg.norm(target.inverse_depth_coefficients)),
                )
                if float(np.linalg.norm(depth_difference)) <= 64.0 * np.finfo(float).eps * coefficient_scale:
                    # Coplanar triangles on the same cube face meet at edges but
                    # do not hide one another.  Treat an ULP-scale plane delta as
                    # equality rather than inventing a visible/hidden sliver.
                    continue
                front_region = _clip_halfplane(
                    occluder.polygon_xy, depth_difference
                )
                if len(front_region) < 3:
                    continue
                next_pieces = []
                for piece in pieces:
                    next_pieces.extend(_subtract_convex(piece, front_region))
                pieces = tuple(next_pieces)
            visible_pieces.extend(pieces)

        area = sum(polygon_area(piece) for piece in visible_pieces)
        area_bound = _area_roundoff_bound(
            *(tuple(visible_pieces) + tuple(t.polygon_xy for t in target_triangles))
        )
        if area > unoccluded_area + area_bound:
            return _empty_render_result(
                GeometryRenderStatus.NUMERIC_INDETERMINATE,
                f"visible area exceeds unoccluded area for facelet {physical_id}",
                image_size,
                geometry,
            )
        if area > unoccluded_area:
            area = unoccluded_area
        angle = math.degrees(math.acos(float(np.clip(facing_cosine, -1.0, 1.0))))
        regions[physical_id] = ProjectedFaceletRegion(
            physical_id=physical_id,
            slot_id=geometry.physical_to_slot[physical_id],
            polygons_xy=tuple(visible_pieces),
            area_px2=float(area),
            unoccluded_area_px2=float(unoccluded_area),
            center_camera=center_camera.copy(),
            normal_camera=normals_camera[physical_id].copy(),
            view_angle_deg=angle,
        )

    visible_ids = tuple(
        physical_id
        for physical_id, region in sorted(regions.items())
        if region.is_visible
    )
    return FaceletRenderResult(
        status=GeometryRenderStatus.OK,
        message="zero-distortion pinhole facelet-shell render completed",
        image_size=(width, height),
        regions_by_physical_id=regions,
        visible_physical_ids=visible_ids,
        geometry=geometry,
        support_scope="PINHOLE_ZERO_DISTORTION_FACELET_SHELL",
    )


def polygon_regions_iou(
    first: ProjectedFaceletRegion, second: ProjectedFaceletRegion
) -> PolygonIoUMeasurement:
    """Measure IoU of two disjoint-piece regions without rasterization.

    The float64 result is useful for diagnostics and as the source for a future
    certified interval wrapper.  Its precision status intentionally prevents it
    from being mistaken for a rigorous threshold decision.
    """

    intersection = 0.0
    for first_polygon in first.polygons_xy:
        for second_polygon in second.polygons_xy:
            overlap = _convex_intersection(first_polygon, second_polygon)
            intersection += polygon_area(overlap)
    area_bound = _area_roundoff_bound(
        *(tuple(first.polygons_xy) + tuple(second.polygons_xy))
    )
    maximum_intersection = min(first.area_px2, second.area_px2)
    if intersection > maximum_intersection + area_bound:
        return PolygonIoUMeasurement(
            intersection_area_px2=float(intersection),
            union_area_px2=None,
            iou=None,
            precision_status="NUMERIC_INDETERMINATE",
            threshold_decision=MetricDecision.INDETERMINATE,
        )
    intersection = min(intersection, maximum_intersection)
    union = first.area_px2 + second.area_px2 - intersection
    iou = None if union <= 0.0 else float(np.clip(intersection / union, 0.0, 1.0))
    return PolygonIoUMeasurement(
        intersection_area_px2=float(intersection),
        union_area_px2=float(union),
        iou=iou,
        precision_status=AREA_PRECISION_STATUS,
        # A point estimate is useful for diagnostics but cannot cross the hard
        # 0.75 acceptance gate without certified lower/upper error bounds.
        threshold_decision=MetricDecision.INDETERMINATE,
    )
