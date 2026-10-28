"""Production-coordinate scene generation for the A192 propagation study."""
from __future__ import annotations

from dataclasses import dataclass
import itertools
import math
from typing import Optional

import cv2
import numpy as np

from core.engine.move_tables import MOVES
from core.metrics.facelet_geometry import (
    FaceletGeometryBatch,
    FaceletRenderResult,
    apply_facelet_moves,
    build_facelet_geometry,
    render_facelet_regions,
)
from core.utils.cube_model import (
    BASE_POSITIONS,
    CENTERS_3D,
    CORNERS_3D_BASE,
    HALF,
    get_dynamic_corners,
    camera_matrix,
)


@dataclass(frozen=True)
class Scene:
    scene_id: int
    seed: int
    width: int
    height: int
    K: np.ndarray
    rvec_gt: np.ndarray
    tvec_gt: np.ndarray
    axis: Optional[str]
    theta1_deg: float
    theta2_deg: float
    moves: tuple[str, ...]
    physical_to_slot: tuple[int, ...]
    cube_bbox: tuple[int, int, int, int]
    centers_xy: np.ndarray
    center_ids: np.ndarray
    corners_xy: np.ndarray
    corner_ids: np.ndarray
    gt_geometry: FaceletGeometryBatch
    gt_render: FaceletRenderResult
    gt_visible_center_mask: np.ndarray
    gt_visible_corner_mask: np.ndarray


@dataclass(frozen=True)
class CubieMesh:
    vertices: np.ndarray
    triangles: np.ndarray
    cubie_ids: np.ndarray


_AXIS_INDEX = {"x": 0, "y": 1, "z": 2}
_AXES = ("x", "y", "z")
_MOVE_FACES = tuple(MOVES.keys())


def _axis_rotation(axis: str, angle_rad: float) -> np.ndarray:
    c, s = math.cos(angle_rad), math.sin(angle_rad)
    if axis == "x":
        return np.array([[1, 0, 0], [0, c, -s], [0, s, c]], dtype=np.float64)
    if axis == "y":
        return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]], dtype=np.float64)
    if axis == "z":
        return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]], dtype=np.float64)
    raise ValueError(axis)


def _uniform_rotation(rng: np.random.Generator) -> np.ndarray:
    u1, u2, u3 = rng.random(3)
    x = math.sqrt(1 - u1) * math.sin(2 * math.pi * u2)
    y = math.sqrt(1 - u1) * math.cos(2 * math.pi * u2)
    z = math.sqrt(u1) * math.sin(2 * math.pi * u3)
    w = math.sqrt(u1) * math.cos(2 * math.pi * u3)
    return np.array([
        [1 - 2 * (y*y + z*z), 2 * (x*y - z*w), 2 * (x*z + y*w)],
        [2 * (x*y + z*w), 1 - 2 * (x*x + z*z), 2 * (y*z - x*w)],
        [2 * (x*z - y*w), 2 * (y*z + x*w), 1 - 2 * (x*x + y*y)],
    ], dtype=np.float64)


def _build_mesh(axis: Optional[str], theta1: float, theta2: float, cubie_half: float = .48) -> CubieMesh:
    coords = np.asarray(list(itertools.product((-1, 0, 1), repeat=3)), dtype=np.int8)
    local = np.asarray(list(itertools.product((-cubie_half, cubie_half), repeat=3)), dtype=np.float64)
    faces = np.asarray(((4, 5, 7, 6), (0, 2, 3, 1), (2, 6, 7, 3),
                        (0, 1, 5, 4), (1, 3, 7, 5), (0, 4, 6, 2)), dtype=np.int32)
    tri_local = np.asarray([t for f in faces for t in ((f[0], f[1], f[2]), (f[0], f[2], f[3]))], dtype=np.int32)
    vertices = np.empty((len(coords) * 8, 3), dtype=np.float64)
    triangles = np.empty((len(coords) * len(tri_local), 3), dtype=np.int32)
    for cid, coord in enumerate(coords):
        rotation = np.eye(3, dtype=np.float64)
        if axis is not None:
            layer = int(coord[_AXIS_INDEX[axis]])
            if layer == 1:
                rotation = _axis_rotation(axis, -math.radians(theta1))
            elif layer == -1:
                rotation = _axis_rotation(axis, math.radians(theta2))
        block = local + coord.astype(np.float64)
        vertices[cid * 8:(cid + 1) * 8] = block @ rotation.T
        triangles[cid * len(tri_local):(cid + 1) * len(tri_local)] = tri_local + cid * 8
    return CubieMesh(vertices, triangles, np.repeat(np.arange(len(coords)), len(tri_local)))


def _ray_hit(point_camera: np.ndarray, triangles_camera: np.ndarray,
             owners: np.ndarray, owner: int) -> bool:
    keep = owners != owner
    triangles = triangles_camera[keep]
    if not len(triangles):
        return False
    a = triangles[:, 0]
    e1 = triangles[:, 1] - a
    e2 = triangles[:, 2] - a
    direction = np.asarray(point_camera, dtype=np.float64)
    h = np.cross(np.broadcast_to(direction, e2.shape), e2)
    det = np.einsum("ij,ij->i", e1, h)
    valid = np.abs(det) > 1e-8
    if not valid.any():
        return False
    inv = np.zeros_like(det)
    inv[valid] = 1.0 / det[valid]
    s = -a
    u = inv * np.einsum("ij,ij->i", s, h)
    q = np.cross(s, e1)
    v = inv * np.einsum("j,ij->i", direction, q)
    t = inv * np.einsum("ij,ij->i", e2, q)
    return bool(np.any(valid & (u >= -1e-8) & (v >= -1e-8) &
                       (u + v <= 1.0 + 1e-8) & (t > 1e-8) & (t < 1.0 - 2e-3)))


def _visible_points(points: np.ndarray, normals: np.ndarray, owners: np.ndarray,
                    mesh: CubieMesh, rvec: np.ndarray, tvec: np.ndarray,
                    K: np.ndarray, width: int, height: int) -> np.ndarray:
    R, _ = cv2.Rodrigues(rvec)
    pts_cam = points @ R.T + tvec.reshape(1, 3)
    normals_cam = normals @ R.T
    projected, _ = cv2.projectPoints(points, rvec, tvec, K, None)
    projected = projected.reshape(-1, 2)
    mesh_cam = mesh.vertices @ R.T + tvec.reshape(1, 3)
    triangles_cam = mesh_cam[mesh.triangles]
    out = np.zeros(len(points), dtype=bool)
    for i, point in enumerate(pts_cam):
        u, v = projected[i]
        if point[2] <= 1e-6 or not (0 <= u < width and 0 <= v < height):
            continue
        if not np.any(normals_cam[i, :, 2] < -1e-6):
            continue
        if not _ray_hit(point, triangles_cam, mesh.cubie_ids, int(owners[i])):
            out[i] = True
    return out


def _state_mapping(rng: np.random.Generator, length: int) -> tuple[tuple[str, ...], tuple[int, ...]]:
    moves: list[str] = []
    mapping = tuple(range(54))
    previous_face = None
    for _ in range(length):
        choices = [m for m in _MOVE_FACES if m[0] != previous_face]
        move = choices[int(rng.integers(0, len(choices)))]
        moves.append(move)
        mapping = apply_facelet_moves(mapping, (move,))
        previous_face = move[0]
    return tuple(moves), mapping


def _project_bbox(mesh: CubieMesh, rvec: np.ndarray, tvec: np.ndarray, K: np.ndarray) -> tuple[float, float, float, float]:
    pts, _ = cv2.projectPoints(mesh.vertices, rvec, tvec, K, None)
    pts = pts.reshape(-1, 2)
    lo = pts.min(axis=0); hi = pts.max(axis=0)
    return float(lo[0]), float(lo[1]), float(hi[0]), float(hi[1])


def generate_scene(scene_id: int, seed: int, width: int = 1280, height: int = 720,
                   max_attempts: int = 200) -> Scene:
    rng = np.random.default_rng(seed)
    K = camera_matrix(width, height, focal_mm=13.0, sensor_h_mm=24.0).astype(np.float64)
    for _ in range(max_attempts):
        mode = rng.choice(("static", "single", "double"), p=(.2, .6, .2))
        axis = None if mode == "static" else _AXES[int(rng.integers(0, 3))]
        theta1 = 0.0 if mode == "static" else float(rng.uniform(3.0, 45.0) * rng.choice((-1, 1)))
        theta2 = 0.0 if mode != "double" else float(rng.uniform(3.0, 45.0) * rng.choice((-1, 1)))
        moves, mapping = _state_mapping(rng, int(rng.integers(0, 21)))
        mesh = _build_mesh(axis, theta1, theta2)
        R = _uniform_rotation(rng)
        rvec, _ = cv2.Rodrigues(R)
        # All projections must use the same stored rotation representation.
        # Mixing the original sampled matrix with its Rodrigues round-trip
        # changes edge rasterization even in an identical-pose self test.
        R, _ = cv2.Rodrigues(rvec)
        desired = float(rng.uniform(.15, .45) * min(width, height))
        fx = float(K[0, 0])
        z = max(5.0, fx * 3.2 / desired)
        tvec = np.array([0.0, 0.0, z], dtype=np.float64)
        for _ in range(2):
            box = _project_bbox(mesh, rvec, tvec, K)
            short = min(box[2] - box[0], box[3] - box[1])
            z *= max(short, 1.0) / desired
        offset = rng.uniform(-.08, .08, size=2) * min(width, height)
        tvec[:2] = offset * tvec[2] / fx
        box = _project_bbox(mesh, rvec, tvec, K)
        cx = (box[0] + box[2]) / 2.0; cy = (box[1] + box[3]) / 2.0
        if box[2] < -0.03 * width or box[0] > 1.03 * width or box[3] < -0.03 * height or box[1] > 1.03 * height:
            continue
        bbox = (int(round(box[0])), int(round(box[1])), int(round(box[2] - box[0])), int(round(box[3] - box[1])))
        centers_3d = CENTERS_3D.astype(np.float64)
        center_normals = (CENTERS_3D / HALF)[:, None, :]
        center_owners = np.asarray([np.where(np.all(np.asarray(list(itertools.product((-1, 0, 1), repeat=3))) == np.sign(p / HALF), axis=1))[0][0] for p in centers_3d], dtype=np.int32)
        # The cubie ids are product order, matching _build_mesh.
        corner_3d = get_dynamic_corners(axis or "x", theta1, theta2).astype(np.float64)
        corner_normals = np.zeros((8, 3, 3), dtype=np.float64)
        for i, point in enumerate(CORNERS_3D_BASE):
            coord = np.sign(point).astype(np.int8)
            corner_rotation = np.eye(3, dtype=np.float64)
            if axis is not None:
                layer = int(coord[_AXIS_INDEX[axis]])
                if layer == 1:
                    corner_rotation = _axis_rotation(axis, -math.radians(theta1))
                elif layer == -1:
                    corner_rotation = _axis_rotation(axis, math.radians(theta2))
            corner_normals[i] = np.diag(coord.astype(np.float64)) @ corner_rotation.T
        corner_owners = np.asarray([int(np.where(np.all(np.asarray(list(itertools.product((-1, 0, 1), repeat=3))) == np.sign(p), axis=1))[0][0]) for p in CORNERS_3D_BASE], dtype=np.int32)
        centers_vis = _visible_points(centers_3d, center_normals, center_owners, mesh, rvec, tvec, K, width, height)
        corners_vis = _visible_points(corner_3d, corner_normals, corner_owners, mesh, rvec, tvec, K, width, height)
        if int(centers_vis.sum()) < 2 or int(corners_vis.sum()) < 2:
            continue
        geometry = build_facelet_geometry(mapping, active_axis=axis,
                                          positive_layer_angle_deg=theta1,
                                          negative_layer_angle_deg=theta2)
        rendered = render_facelet_regions(geometry, camera_matrix=K,
                                          rotation_model_to_camera=R,
                                          translation_model_to_camera=tvec,
                                          image_size=(width, height))
        if rendered.status.value != "OK" or not rendered.visible_physical_ids:
            continue
        return Scene(
            scene_id=scene_id, seed=seed, width=width, height=height, K=K,
            rvec_gt=rvec, tvec_gt=tvec, axis=axis, theta1_deg=theta1,
            theta2_deg=theta2, moves=moves, physical_to_slot=mapping,
            cube_bbox=bbox, centers_xy=cv2.projectPoints(centers_3d, rvec, tvec, K, None)[0].reshape(-1, 2),
            center_ids=np.arange(6, dtype=np.int32), corners_xy=cv2.projectPoints(corner_3d, rvec, tvec, K, None)[0].reshape(-1, 2),
            corner_ids=np.arange(8, dtype=np.int32), gt_geometry=geometry,
            gt_render=rendered, gt_visible_center_mask=centers_vis,
            gt_visible_corner_mask=corners_vis,
        )
    raise RuntimeError(f"could not generate valid scene {scene_id} after {max_attempts} attempts")
