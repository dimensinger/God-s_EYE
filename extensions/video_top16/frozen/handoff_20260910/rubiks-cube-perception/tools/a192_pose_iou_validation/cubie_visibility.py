"""Independent raster depth correction for exposed cubie side walls.

The production analytic facelet renderer resolves the facelet shell.  This
adapter adds a separate cubie-triangle depth buffer so a partially turned
layer can occlude a facelet with an exposed plastic side wall.
"""
from __future__ import annotations

import cv2
import numpy as np

from .scene_generator import Scene, _build_mesh


def _plane_inverse_depth(projected: np.ndarray, depths: np.ndarray) -> np.ndarray | None:
    matrix = np.column_stack((projected[:, 0], projected[:, 1], np.ones(3)))
    try:
        return np.linalg.solve(matrix, 1.0 / depths)
    except np.linalg.LinAlgError:
        return None


def _update_triangle_depth(depth: np.ndarray, projected: np.ndarray, inv_z: np.ndarray) -> None:
    h, w = depth.shape
    lo = np.floor(np.min(projected, axis=0)).astype(int)
    hi = np.ceil(np.max(projected, axis=0)).astype(int)
    x0, y0 = max(0, lo[0]), max(0, lo[1])
    x1, y1 = min(w - 1, hi[0]), min(h - 1, hi[1])
    if x1 < x0 or y1 < y0:
        return
    # Depth planes belong to the original floating-point triangles. Rounding
    # vertices before coverage testing can extrapolate an occluder's plane
    # outside that triangle and incorrectly erase visible facelet pixels.
    # Test the same native integer sample positions used by the facelet masks.
    matrix = np.column_stack((projected, np.ones(3)))
    try:
        inverse = np.linalg.inv(matrix)
    except np.linalg.LinAlgError:
        return
    xx_grid = np.arange(x0, x1 + 1, dtype=float)[None, :]
    yy_grid = np.arange(y0, y1 + 1, dtype=float)[:, None]
    inside = np.ones((y1-y0+1, x1-x0+1), dtype=bool)
    for j in range(3):
        barycentric = xx_grid*inverse[0, j] + yy_grid*inverse[1, j] + inverse[2, j]
        inside &= barycentric >= -1e-9
    ys, xs = np.nonzero(inside)
    if not len(xs):
        return
    xx = xs.astype(np.float64) + x0
    yy = ys.astype(np.float64) + y0
    values = inv_z[0] * xx + inv_z[1] * yy + inv_z[2]
    current = depth[ys + y0, xs + x0]
    depth[ys + y0, xs + x0] = np.maximum(current, values)


def render_facelet_masks_with_cubie_depth(
    scene: Scene,
    geometry,
    render,
    rvec: np.ndarray,
    tvec: np.ndarray,
    K: np.ndarray,
    scale: int = 1,
    active_axis: str | None = None,
    positive_layer_angle_deg: float = 0.0,
    negative_layer_angle_deg: float = 0.0,
) -> dict[int, np.ndarray]:
    width, height = scene.width * scale, scene.height * scale
    rotation, _ = cv2.Rodrigues(np.asarray(rvec, dtype=np.float64).reshape(3, 1))
    translation = np.asarray(tvec, dtype=np.float64).reshape(3)
    # The caller must provide the turn state belonging to *this* geometry.
    # In particular, a predicted render must never borrow the GT scene turn.
    mesh = _build_mesh(active_axis, positive_layer_angle_deg,
                       negative_layer_angle_deg)
    vertices_camera = mesh.vertices @ rotation.T + translation.reshape(1, 3)
    depth = np.full((height, width), -np.inf, dtype=np.float64)
    for tri in mesh.triangles:
        points_camera = vertices_camera[tri]
        if np.any(points_camera[:, 2] <= 1e-6):
            continue
        homogeneous = points_camera @ (K * 1.0).T
        projected = homogeneous[:, :2] / homogeneous[:, 2:3]
        plane = _plane_inverse_depth(projected, points_camera[:, 2])
        if plane is not None and np.all(np.isfinite(projected)):
            _update_triangle_depth(depth, projected, plane)

    masks: dict[int, np.ndarray] = {}
    corners = np.asarray(geometry.corners_model, dtype=np.float64)
    corners_camera = corners @ rotation.T + translation.reshape(1, 3)
    for physical_id, region in render.regions_by_physical_id.items():
        facelet_projected = (corners_camera[physical_id] @ K.T)
        facelet_projected = facelet_projected[:, :2] / facelet_projected[:, 2:3]
        plane = _plane_inverse_depth(facelet_projected[[0, 1, 2]], corners_camera[physical_id, [0, 1, 2], 2])
        if plane is None:
            continue
        mask = np.zeros((height, width), dtype=np.uint8)
        for polygon in region.polygons_xy:
            # ``render`` was produced with the already-scaled K and thus
            # its polygons are already in the target raster coordinates.
            vertices_2d = np.rint(np.asarray(polygon)).astype(np.int32)
            if len(vertices_2d) >= 3:
                cv2.fillPoly(mask, [vertices_2d], 1)
        ys, xs = np.nonzero(mask)
        if len(xs):
            target_depth = plane[0] * xs + plane[1] * ys + plane[2]
            keep = target_depth >= depth[ys, xs] - 2e-7
            filtered = np.zeros_like(mask)
            filtered[ys[keep], xs[keep]] = 1
            masks[int(physical_id)] = filtered.astype(bool)
    return masks
