"""C7 first implementation: share triangle terms and batch exact ray tests.

No geometric approximation or box rejection. Keep the original ray thresholds,
owner exclusion and perspective-facing checks. Sequential context use only.
"""
from contextlib import contextmanager
from functools import lru_cache
import cv2
import numpy as np
from tools.a192_pose_iou_validation import candidate_visibility as old


def ray_hits(points, triangles, owners, point_owners):
    """Original per-triangle expressions, broadcast over independent rays."""
    if not len(points):
        return np.zeros(0, dtype=bool)
    a = triangles[:, 0]
    e1 = triangles[:, 1] - a
    e2 = triangles[:, 2] - a
    s = -a
    q = np.cross(s, e1)
    h = np.cross(np.asarray(points)[:, None, :], e2[None, :, :])
    det = np.einsum('ij,pij->pi', e1, h)
    valid = np.abs(det) > 1e-8
    inv = np.zeros_like(det)
    inv[valid] = 1.0 / det[valid]
    u = inv * np.einsum('ij,pij->pi', s, h)
    v = inv * np.einsum('pj,ij->pi', points, q)
    t = inv * np.einsum('ij,ij->i', e2, q)[None, :]
    other = np.asarray(point_owners)[:, None] != owners[None, :]
    hit = valid & other & (u >= -1e-8) & (v >= -1e-8)
    hit &= (u + v <= 1.0 + 1e-8) & (t > 1e-8) & (t < 1.0 - 2e-3)
    result = hit.any(axis=1)
    # Keep the original arithmetic for threshold-near and nonfinite cases.
    near = (np.abs(np.abs(det) - 1e-8) <= 1e-12)
    near |= valid & ((np.abs(u + 1e-8) <= 1e-12) |
        (np.abs(v + 1e-8) <= 1e-12) |
        (np.abs(u + v - 1.0 - 1e-8) <= 1e-12) |
        (np.abs(t - 1e-8) <= 1e-12) |
        (np.abs(t - 1.0 + 2e-3) <= 1e-12))
    near |= ~np.isfinite(det + u + v + t)
    for index in np.flatnonzero((near & other).any(axis=1)):
        result[index] = old._ray_hit(points[index], triangles, owners,
                                     int(point_owners[index]))
    return result


def compute(qvalues, kvals, image, corner_values, center_values, report):
    q = np.asarray(qvalues); K = np.asarray(kvals).reshape(3, 3)
    base = np.asarray(corner_values).reshape(8, 3)
    centers = np.asarray(center_values).reshape(6, 3)
    corners = base.copy(); normals = []
    for i, p in enumerate(base):
        turn = old._axis_rotation('z', -q[6] if p[2] > 0 else q[7])
        corners[i] = p @ turn.T
        normals.append(np.diag(np.sign(p)) @ turn.T)
    mesh = old._build_mesh('z', float(np.degrees(q[6])), float(np.degrees(q[7])))
    R = cv2.Rodrigues(q[:3])[0]
    triangles = (mesh.vertices @ R.T + q[3:6])[mesh.triangles]
    masks = []; rays = []; ray_owners = []; destinations = []
    blocks = [(corners, np.asarray(normals), base),
        (centers, (centers / np.linalg.norm(centers, axis=1)[:, None])[:, None, :], centers)]
    for block, (points, ns, owner_points) in enumerate(blocks):
        xyz = points @ R.T + q[3:6]; normal_cam = ns @ R.T
        homogeneous = xyz @ K.T
        xy = homogeneous[:, :2] / homogeneous[:, 2:]
        owners = [int(np.flatnonzero(np.all(old.COORDS == np.sign(p), axis=1))[0])
                  for p in owner_points]
        visible = np.zeros(len(points), bool); masks.append(visible)
        for i, p in enumerate(xyz):
            if p[2] <= 1e-6 or not np.isfinite(xy[i]).all():
                continue
            if not (0 <= xy[i, 0] < image[0] and 0 <= xy[i, 1] < image[1]):
                continue
            if not np.any(normal_cam[i] @ (-p) > 1e-8):
                continue
            rays.append(p); ray_owners.append(owners[i]); destinations.append((block, i))
    hits = ray_hits(np.asarray(rays).reshape(-1, 3), triangles,
                    mesh.cubie_ids, np.asarray(ray_owners))
    for hit, (block, index) in zip(hits, destinations):
        masks[block][index] = not hit
    for mask in masks:
        mask.setflags(write=False)
    report['states'] += 1; report['rays'] += len(rays)
    report['triangle_preparations'] += int(bool(rays))
    report['original_triangle_preparations'] += len(rays)
    return tuple(masks)


@contextmanager
def enabled():
    """One-frame lifetime; never patch the frozen source file."""
    original = old._cached
    report = dict(states=0, rays=0, triangle_preparations=0,
                  original_triangle_preparations=0, geometric_approximation=False)
    @lru_cache(maxsize=256)
    def cached(qvalues, kvals, image, corner_values, center_values):
        return compute(qvalues, kvals, image, corner_values, center_values, report)
    old._cached = cached
    try:
        yield report
    finally:
        report['cache_hits'] = cached.cache_info().hits
        cached.cache_clear()
        old._cached = original
