"""Isolated v0.6.2 experiment: compiled exact cubie projection and ray tests.

This module deliberately keeps the original 27 cubies, 12 triangles per cubie,
owner exclusion and the original ray/triangle tolerances.  It is a component
experiment until its output has been compared with the frozen v0.5.7 runner.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

_vendor = Path(__file__).resolve().parent / "vendor"
if sys.platform == "win32" and sys.version_info[:2] == (3, 10) and str(_vendor) not in sys.path:
    sys.path.insert(0, str(_vendor))
from numba import njit

from core.utils.cube_model import CENTERS_3D, CORNERS_3D_BASE


def _constants():
    from itertools import product

    coords = np.asarray(list(product((-1.0, 0.0, 1.0), repeat=3)), dtype=np.float64)
    local = np.asarray(list(product((-.48, .48), repeat=3)), dtype=np.float64)
    faces = np.asarray(((4, 5, 7, 6), (0, 2, 3, 1), (2, 6, 7, 3),
                        (0, 1, 5, 4), (1, 3, 7, 5), (0, 4, 6, 2)), dtype=np.int64)
    tri = np.asarray([t for face in faces for t in ((face[0], face[1], face[2]),
                                                   (face[0], face[2], face[3]))], dtype=np.int64)
    corners = np.asarray(CORNERS_3D_BASE, dtype=np.float64)
    centers = np.asarray(CENTERS_3D, dtype=np.float64)
    owners = np.empty(14, dtype=np.int64)
    for i, p in enumerate(np.vstack((corners, centers))):
        sign = np.sign(p)
        owners[i] = int(np.flatnonzero((coords == sign).all(axis=1))[0])
    return coords, local, tri, corners, centers, owners


COORDS, LOCAL, TRI, CORNERS, CENTERS, OWNERS = _constants()


@njit(cache=True)
def _rotation(r):
    """OpenCV Rodrigues formula in double precision, with small-angle series."""
    x, y, z = r[0], r[1], r[2]
    t2 = x*x + y*y + z*z
    if t2 < 1e-12:
        a = 1. - t2 / 6. + t2*t2 / 120.
        b = .5 - t2 / 24. + t2*t2 / 720.
    else:
        t = np.sqrt(t2)
        a = np.sin(t) / t
        b = (1. - np.cos(t)) / t2
    R = np.empty((3, 3), np.float64)
    R[0, 0] = 1. - b * (y*y + z*z)
    R[0, 1] = -a*z + b*x*y
    R[0, 2] = a*y + b*x*z
    R[1, 0] = a*z + b*x*y
    R[1, 1] = 1. - b * (x*x + z*z)
    R[1, 2] = -a*x + b*y*z
    R[2, 0] = -a*y + b*x*z
    R[2, 1] = a*x + b*y*z
    R[2, 2] = 1. - b * (x*x + y*y)
    return R


@njit(cache=True)
def _camera(model, R, q):
    out = np.empty(3, np.float64)
    for j in range(3):
        out[j] = q[3+j]
        for k in range(3):
            out[j] += R[j, k] * model[k]
    return out


@njit(cache=True)
def _turn_z(model, c, s):
    out = np.empty(3, np.float64)
    out[0] = c*model[0] - s*model[1]
    out[1] = s*model[0] + c*model[1]
    out[2] = model[2]
    return out


@njit(cache=True)
def _cross(a, b):
    out = np.empty(3, np.float64)
    out[0] = a[1]*b[2] - a[2]*b[1]
    out[1] = a[2]*b[0] - a[0]*b[2]
    out[2] = a[0]*b[1] - a[1]*b[0]
    return out


@njit(cache=True)
def _dot(a, b):
    return a[0]*b[0] + a[1]*b[1] + a[2]*b[2]


@njit(cache=True)
def _ray_hit(point, vertices, tri, owner):
    """Original Moller-Trumbore segment test, preserving triangle order."""
    near = False
    px, py, pz = point[0], point[1], point[2]
    for cid in range(27):
        if cid == owner:
            continue
        for ti in range(12):
            ia, ib, ic = tri[ti, 0], tri[ti, 1], tri[ti, 2]
            ax = vertices[cid, ia, 0]
            ay = vertices[cid, ia, 1]
            az = vertices[cid, ia, 2]
            e1x = vertices[cid, ib, 0] - ax
            e1y = vertices[cid, ib, 1] - ay
            e1z = vertices[cid, ib, 2] - az
            e2x = vertices[cid, ic, 0] - ax
            e2y = vertices[cid, ic, 1] - ay
            e2z = vertices[cid, ic, 2] - az
            hx = py*e2z - pz*e2y
            hy = pz*e2x - px*e2z
            hz = px*e2y - py*e2x
            det = e1x*hx + e1y*hy + e1z*hz
            if np.abs(np.abs(det) - 1e-8) <= 1e-12:
                near = True
            if not np.abs(det) > 1e-8:
                continue
            inv = 1. / det
            u = inv * (-ax*hx - ay*hy - az*hz)
            cx = -ay*e1z + az*e1y
            cy = -az*e1x + ax*e1z
            cz = -ax*e1y + ay*e1x
            v = inv * (px*cx + py*cy + pz*cz)
            t = inv * (e2x*cx + e2y*cy + e2z*cz)
            if (np.abs(u + 1e-8) <= 1e-12 or
                np.abs(v + 1e-8) <= 1e-12 or
                np.abs(u + v - 1. - 1e-8) <= 1e-12 or
                np.abs(t - 1e-8) <= 1e-12 or
                np.abs(t - 1. + 2e-3) <= 1e-12):
                near = True
            if (u >= -1e-8 and v >= -1e-8 and u + v <= 1. + 1e-8
                    and t > 1e-8 and t < 1. - 2e-3):
                return True, near
    return False, near


@njit(cache=True)
def _state(q, K, image, coords, local, tri, corner_base, center_base, owners):
    R = _rotation(q[:3])
    c_top, s_top = np.cos(-q[6]), np.sin(-q[6])
    c_bottom, s_bottom = np.cos(q[7]), np.sin(q[7])
    vertices = np.empty((27, 8, 3), np.float64)
    for cid in range(27):
        layer = coords[cid, 2]
        for vi in range(8):
            model = coords[cid] + local[vi]
            if layer > .5:
                model = _turn_z(model, c_top, s_top)
            elif layer < -.5:
                model = _turn_z(model, c_bottom, s_bottom)
            vertices[cid, vi] = _camera(model, R, q)
    uv = np.empty((14, 2), np.float64)
    mask = np.zeros(14, np.bool_)
    near = False
    for ki in range(14):
        if ki < 8:
            raw = corner_base[ki]
            if raw[2] > 0.:
                model = _turn_z(raw, c_top, s_top)
                ct, st = c_top, s_top
            else:
                model = _turn_z(raw, c_bottom, s_bottom)
                ct, st = c_bottom, s_bottom
        else:
            raw = center_base[ki-8]
            model = raw
            ct, st = 1., 0.
        point = _camera(model, R, q)
        homogeneous = K @ point
        uv[ki, 0] = homogeneous[0] / homogeneous[2]
        uv[ki, 1] = homogeneous[1] / homogeneous[2]
        if not (point[2] > 1e-6 and np.isfinite(uv[ki, 0]) and
                np.isfinite(uv[ki, 1]) and 0 <= uv[ki, 0] < image[0] and
                0 <= uv[ki, 1] < image[1]):
            continue
        front = False
        if ki < 8:
            for axis in range(3):
                normal = np.zeros(3, np.float64)
                normal[axis] = 1. if raw[axis] > 0. else -1.
                rotated = _turn_z(normal, ct, st)
                n_cam = R @ rotated
                if -_dot(n_cam, point) > 1e-8:
                    front = True
                    break
        else:
            n_cam = R @ (raw / np.sqrt(_dot(raw, raw)))
            front = -_dot(n_cam, point) > 1e-8
        if not front:
            continue
        hit, close = _ray_hit(point, vertices, tri, owners[ki])
        near = near or close
        mask[ki] = not hit
    return uv, mask, near


def state(q: np.ndarray, K: np.ndarray, image_size: tuple[int, int]):
    """Return projected points, exact visible mask, near-boundary diagnostic."""
    q = np.ascontiguousarray(q, dtype=np.float64)
    K = np.ascontiguousarray(K, dtype=np.float64)
    image = np.ascontiguousarray(image_size, dtype=np.float64)
    if q.shape != (8,) or K.shape != (3, 3) or image.shape != (2,):
        raise ValueError(f"Invalid state, K, or image size: {q.shape}, {K.shape}, {image.shape}")
    return _state(q, K, image, COORDS, LOCAL, TRI, CORNERS, CENTERS, OWNERS)


@njit(cache=True)
def _right_jacobian(r):
    t2 = r[0]*r[0] + r[1]*r[1] + r[2]*r[2]
    if t2 < 1e-8:
        a = .5 - t2/24. + t2*t2/720.
        b = 1./6. - t2/120. + t2*t2/5040.
    else:
        t = np.sqrt(t2)
        a = (1. - np.cos(t))/t2
        b = (t - np.sin(t))/(t2*t)
    s = np.array([[0., -r[2], r[1]], [r[2], 0., -r[0]],
                  [-r[1], r[0], 0.]])
    return np.eye(3) - a*s + b*(s @ s)


@njit(cache=True)
def _project_jacobian(q, K, corner_base, center_base):
    R = _rotation(q[:3])
    jr = _right_jacobian(q[:3])
    c_top, s_top = np.cos(-q[6]), np.sin(-q[6])
    c_bottom, s_bottom = np.cos(q[7]), np.sin(q[7])
    uv = np.empty((14, 2), np.float64)
    jac = np.zeros((14, 2, 8), np.float64)
    for i in range(14):
        dmodel = np.zeros((3, 2), np.float64)
        if i < 8:
            raw = corner_base[i]
            if i < 4:
                model = _turn_z(raw, c_top, s_top)
                sign, layer = -1., 0
            else:
                model = _turn_z(raw, c_bottom, s_bottom)
                sign, layer = 1., 1
            dmodel[0, layer] = -sign*model[1]
            dmodel[1, layer] = sign*model[0]
        else:
            model = center_base[i-8]
        point = _camera(model, R, q)
        h = K @ point
        uv[i, 0] = h[0] / h[2]
        uv[i, 1] = h[1] / h[2]
        camera_j = np.zeros((3, 8), np.float64)
        skew = np.array([[0., -model[2], model[1]],
                         [model[2], 0., -model[0]],
                         [-model[1], model[0], 0.]])
        camera_j[:, :3] = -(R @ skew @ jr)
        for a in range(3):
            camera_j[a, 3+a] = 1.
        camera_j[:, 6:8] = R @ dmodel
        for axis in range(2):
            pixel_j = (K[axis] - uv[i, axis]*K[2]) / h[2]
            for p in range(8):
                jac[i, axis, p] = pixel_j @ camera_j[:, p]
    return uv, jac


@njit(cache=True)
def _frozen(q, K, xy, weight, slots, delta, unmatched, sigma, mask,
            corners, centers):
    p = len(delta)
    n = len(slots)
    uv, duv = _project_jacobian(q, K, corners, centers)
    residual = unmatched.reshape(2*n).copy()
    jac = np.zeros((2*n, p), np.float64)
    for i in range(n):
        slot = slots[i]
        if slot < 0 or not mask[slot]:
            continue
        z0 = (uv[slot, 0] - xy[i, 0])/sigma
        z1 = (uv[slot, 1] - xy[i, 1])/sigma
        rr = np.sqrt(z0*z0 + z1*z1)
        sw = np.sqrt(weight[i])
        if rr <= 1.:
            factor = 1.
            radial = 0.
        else:
            factor = np.sqrt(2.*rr - 1.)/rr
            radial = factor * (1./(2.*rr - 1.) - 1./rr)/rr
        residual[2*i] = z0 * factor * sw
        residual[2*i+1] = z1 * factor * sw
        for j in range(p):
            dz0 = duv[slot, 0, j]*delta[j]/sigma
            dz1 = duv[slot, 1, j]*delta[j]/sigma
            dot = z0*dz0 + z1*dz1
            jac[2*i, j] = sw * (factor*dz0 + radial*z0*dot)
            jac[2*i+1, j] = sw * (factor*dz1 + radial*z1*dot)
    return residual, jac


def frozen_residual_and_jacobian(q, K, xy, weight, slots, delta,
                                 unmatched, sigma, mask):
    """Compiled direct derivative for one fixed assignment/visible state."""
    return _frozen(np.ascontiguousarray(q, dtype=np.float64),
                   np.ascontiguousarray(K, dtype=np.float64),
                   np.ascontiguousarray(xy, dtype=np.float64),
                   np.ascontiguousarray(weight, dtype=np.float64),
                   np.ascontiguousarray(slots, dtype=np.int64),
                   np.ascontiguousarray(delta, dtype=np.float64),
                   np.ascontiguousarray(unmatched, dtype=np.float64),
                   float(sigma), np.ascontiguousarray(mask, dtype=np.bool_),
                   CORNERS, CENTERS)
