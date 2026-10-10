"""v0.6.3 experimental self-visibility in each cube layer's local frame.

The public ``compute_local`` signature matches visibility_prepared.compute.
It preserves candidate_visibility's perspective, owner and triangle rules.
The optional cubie boxes only reject impossible ray/triangle pairs; ambiguous
box cases retain the original triangles. Nothing here uses ground truth.
"""
from __future__ import annotations

import cv2
import numpy as np

from core.metrics.facelet_geometry import build_facelet_geometry
from tools.a192_pose_iou_validation import candidate_visibility as old
from tools.a192_pose_iou_validation.scene_generator import _axis_rotation, _build_mesh
from tools.pose_speedup_v01.surface_guard import SurfaceGuard
from tools.pose_mixed_joint.candidate_helpers import state


_MESH = _build_mesh(None, 0.0, 0.0)
_TRI_ALL = _MESH.vertices[_MESH.triangles]
_LAYER_TRI = tuple(np.flatnonzero(old.COORDS[_MESH.cubie_ids, 2] == z)
                   for z in (1, 0, -1))
_LAYER_CUBIES = tuple(np.flatnonzero(old.COORDS[:, 2] == z)
                      for z in (1, 0, -1))
_STATIC = tuple(_TRI_ALL[ids] for ids in _LAYER_TRI)
_OWNERS = tuple(_MESH.cubie_ids[ids] for ids in _LAYER_TRI)
_TRI_CUBIE_SLOT = tuple(np.repeat(np.arange(9), 12) for _ in range(3))
_BOX_MIN = np.asarray([old.COORDS[ids].astype(float) - .48 for ids in _LAYER_CUBIES])
_BOX_MAX = np.asarray([old.COORDS[ids].astype(float) + .48 for ids in _LAYER_CUBIES])


def _possible_cubies(origins: np.ndarray, directions: np.ndarray, layer: int,
                     expansion: float = 1e-6) -> np.ndarray:
    """Conservative segment-vs-cubie AABB test, shape (rays, nine cubies)."""
    if not len(origins):
        return np.zeros((0, 9), bool)
    lo = _BOX_MIN[layer][None] - expansion
    hi = _BOX_MAX[layer][None] + expansion
    o = origins[:, None, :]
    d = directions[:, None, :]
    parallel = np.abs(d) < 1e-14
    outside = parallel & ((o < lo) | (o > hi))
    safe = np.where(parallel, 1.0, d)
    v1 = (lo - o) / safe
    v2 = (hi - o) / safe
    near = np.where(parallel, -np.inf, np.minimum(v1, v2))
    far = np.where(parallel, np.inf, np.maximum(v1, v2))
    entry = np.max(near, axis=2)
    leave = np.min(far, axis=2)
    possible = (~np.any(outside, axis=2)) & (entry <= leave + 1e-12)
    possible &= (leave >= -1e-8) & (entry <= 1.0 + 1e-8)
    uncertain = ~np.isfinite(origins).all(axis=1) | ~np.isfinite(directions).all(axis=1)
    possible[uncertain] = True
    return possible


def _ray_hits_layer(origins: np.ndarray, directions: np.ndarray, layer: int,
                    point_owners: np.ndarray, *, boxes: bool,
                    report: dict) -> np.ndarray:
    """Same Moller-Trumbore expressions as the original, per local layer."""
    if not len(directions):
        return np.zeros(0, bool)
    possible = None
    tri_ids = None
    if boxes:
        possible = _possible_cubies(origins, directions, layer)
        active_cubies = np.flatnonzero(possible.any(axis=0))
        if not len(active_cubies):
            report['boxes_rejected'] += int((point_owners[:, None] != _OWNERS[layer][None]).sum())
            return np.zeros(len(directions), bool)
        tri_ids = (active_cubies[:, None] * 12 + np.arange(12)[None]).ravel()
    tri = _STATIC[layer] if tri_ids is None else _STATIC[layer][tri_ids]
    triangle_owners = _OWNERS[layer] if tri_ids is None else _OWNERS[layer][tri_ids]
    a = tri[:, 0]
    e1 = tri[:, 1] - a
    e2 = tri[:, 2] - a
    s = origins[:, None, :] - a[None]
    h = np.cross(directions[:, None, :], e2[None])
    det = np.einsum('ij,rij->ri', e1, h)
    valid = np.abs(det) > 1e-8
    inv = np.zeros_like(det)
    inv[valid] = 1.0 / det[valid]
    u = inv * np.einsum('rij,rij->ri', s, h)
    q = np.cross(s, e1[None])
    v = inv * np.einsum('rj,rij->ri', directions, q)
    t = inv * np.einsum('ij,rij->ri', e2, q)
    other = point_owners[:, None] != triangle_owners[None]
    eligible = other
    if boxes:
        eligible = other & possible[:, tri_ids // 12]
        original_other = point_owners[:, None] != _OWNERS[layer][None]
        report['boxes_rejected'] += int(original_other.sum() - eligible.sum())
    report['triangles_checked'] += int(eligible.sum())
    hit = eligible & valid & (u >= -1e-8) & (v >= -1e-8)
    hit &= (u + v <= 1.0 + 1e-8) & (t > 1e-8) & (t < 1.0 - 2e-3)
    # Close to a floating point boundary, the camera-frame calculation decides.
    near = (np.abs(np.abs(det) - 1e-8) <= 1e-12)
    near |= valid & ((np.abs(u + 1e-8) <= 1e-12) |
                     (np.abs(v + 1e-8) <= 1e-12) |
                     (np.abs(u + v - 1.0 - 1e-8) <= 1e-12) |
                     (np.abs(t - 1e-8) <= 1e-12) |
                     (np.abs(t - 1.0 + 2e-3) <= 1e-12))
    report['near'] |= bool((near & eligible).any())
    return hit.any(axis=1)


def compute_local(qvalues, kvals, image, corner_values, center_values,
                  report: dict | None = None, *, boxes: bool = False,
                  fallback_near: bool = True):
    """Return 8 corner and 6 center visibility flags, as the frozen baseline."""
    if report is None:
        report = {}
    report.setdefault('states', 0)
    report.setdefault('rays', 0)
    report.setdefault('triangles_checked', 0)
    report.setdefault('boxes_rejected', 0)
    report.setdefault('near_fallbacks', 0)
    q = np.asarray(qvalues, float)
    K = np.asarray(kvals, float).reshape(3, 3)
    base = np.asarray(corner_values, float).reshape(8, 3)
    centers = np.asarray(center_values, float).reshape(6, 3)
    corners = base.copy()
    normals = []
    for i, p in enumerate(base):
        turn = _axis_rotation('z', -q[6] if p[2] > 0 else q[7])
        corners[i] = p @ turn.T
        normals.append(np.diag(np.sign(p)) @ turn.T)
    R = cv2.Rodrigues(q[:3])[0]
    xyz = np.vstack((corners, centers)) @ R.T + q[3:6]
    normal_corners = np.asarray(normals) @ R.T
    normal_centers = (centers / np.linalg.norm(centers, axis=1)[:, None])[:, None, :] @ R.T
    all_normals = [*normal_corners, *normal_centers]
    homog = xyz @ K.T
    xy = homog[:, :2] / homog[:, 2:]
    owners = np.asarray([np.flatnonzero(np.all(old.COORDS == np.sign(p), axis=1))[0]
                         for p in np.vstack((base, centers))], int)
    eligible = np.asarray([
        bool(p[2] > 1e-6 and np.isfinite(xy[i]).all()
             and 0 <= xy[i, 0] < image[0] and 0 <= xy[i, 1] < image[1]
             and np.any(all_normals[i] @ (-p) > 1e-8))
        for i, p in enumerate(xyz)], bool)
    result = np.zeros(14, bool)
    rays = xyz[eligible]
    ray_owners = owners[eligible]
    if len(rays):
        C = -q[3:6] @ R
        hit = np.zeros(len(rays), bool)
        near_any = False
        for layer, angle in enumerate((-q[6], 0.0, q[7])):
            A = _axis_rotation('z', angle)
            origin = np.broadcast_to(C @ A, (len(rays), 3))
            direction = (rays @ R) @ A
            local_report = dict(triangles_checked=0, boxes_rejected=0, near=False)
            hit |= _ray_hits_layer(origin, direction, layer, ray_owners,
                                   boxes=boxes, report=local_report)
            report['triangles_checked'] += local_report['triangles_checked']
            report['boxes_rejected'] += local_report['boxes_rejected']
            near_any |= local_report['near']
        if near_any and fallback_near:
            from tools.pose_speedup_v02.visibility_prepared import compute
            report['near_fallbacks'] += 1
            return compute(qvalues, kvals, image, corner_values, center_values,
                           dict(states=0, rays=0, triangle_preparations=0,
                                original_triangle_preparations=0))
        result[np.flatnonzero(eligible)] = ~hit
    report['states'] += 1
    report['rays'] += len(rays)
    output = (result[:8], result[8:])
    for arr in output:
        arr.setflags(write=False)
    return output


_FACELET_ZERO = build_facelet_geometry(active_axis='z',
                                       positive_layer_angle_deg=0.,
                                       negative_layer_angle_deg=0.)
_SURFACE_RMAX = float(np.linalg.norm(_FACELET_ZERO.corners_model.reshape(-1, 3),
                                     axis=1).max())


class FastSurfaceGuard(SurfaceGuard):
    """Accept only states with a certified positive whole-surface depth bound."""

    def __init__(self):
        super().__init__()
        self.quick_accepts = 0

    def valid(self, candidate, stage):
        q = np.asarray(candidate['q'], float) if 'q' in candidate else state(candidate)
        if (q.shape == (8,) and np.isfinite(q).all()
                and candidate.get('axis', 'z') == 'z'
                and q[5] > _SURFACE_RMAX + 1e-9):
            self.requests += 1
            self.quick_accepts += 1
            return True
        return super().valid(candidate, stage)


def geometry_contract():
    return dict(cubies=27, triangles=324, triangles_per_cubie=12,
                owner_numbering='itertools.product((-1,0,1), repeat=3)',
                cubie_centers='-1,0,+1 on each model axis',
                cubie_half_edge=.48, surface_half_edge=.5,
                owner_exclusion=True, perspective_front_facing=True,
                det_epsilon=1e-8, barycentric_epsilon=1e-8,
                ray_start_epsilon=1e-8, ray_end_exclusion=.002,
                layers=[1, 0, -1], positive_layer_angle=-1,
                negative_layer_angle=1, surface_rmax=_SURFACE_RMAX,
                surface_quick_margin=1e-9)
