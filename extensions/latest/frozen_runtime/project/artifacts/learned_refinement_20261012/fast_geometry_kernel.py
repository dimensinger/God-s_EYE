"""Source-identical compiled geometry functions, local research copy."""
import numpy as np
from numba import njit

@njit(cache=True, fastmath=False)
def _rotation(r):
    """OpenCV Rodrigues formula in double precision, with small-angle series."""
    x, y, z = (r[0], r[1], r[2])
    t2 = x * x + y * y + z * z
    if t2 < 1e-12:
        a = 1.0 - t2 / 6.0 + t2 * t2 / 120.0
        b = 0.5 - t2 / 24.0 + t2 * t2 / 720.0
    else:
        t = np.sqrt(t2)
        a = np.sin(t) / t
        b = (1.0 - np.cos(t)) / t2
    R = np.empty((3, 3), np.float64)
    R[0, 0] = 1.0 - b * (y * y + z * z)
    R[0, 1] = -a * z + b * x * y
    R[0, 2] = a * y + b * x * z
    R[1, 0] = a * z + b * x * y
    R[1, 1] = 1.0 - b * (x * x + z * z)
    R[1, 2] = -a * x + b * y * z
    R[2, 0] = -a * y + b * x * z
    R[2, 1] = a * x + b * y * z
    R[2, 2] = 1.0 - b * (x * x + y * y)
    return R

@njit(cache=True, fastmath=False)
def _camera(model, R, q):
    out = np.empty(3, np.float64)
    for j in range(3):
        out[j] = q[3 + j]
        for k in range(3):
            out[j] += R[j, k] * model[k]
    return out

@njit(cache=True, fastmath=False)
def _turn_z(model, c, s):
    out = np.empty(3, np.float64)
    out[0] = c * model[0] - s * model[1]
    out[1] = s * model[0] + c * model[1]
    out[2] = model[2]
    return out

@njit(cache=True, fastmath=False)
def _cross(a, b):
    out = np.empty(3, np.float64)
    out[0] = a[1] * b[2] - a[2] * b[1]
    out[1] = a[2] * b[0] - a[0] * b[2]
    out[2] = a[0] * b[1] - a[1] * b[0]
    return out

@njit(cache=True, fastmath=False)
def _dot(a, b):
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]

@njit(cache=True, fastmath=False)
def _ray_hit(point, vertices, tri, owner):
    """Original Moller-Trumbore segment test, preserving triangle order."""
    near = False
    px, py, pz = (point[0], point[1], point[2])
    for cid in range(27):
        if cid == owner:
            continue
        for ti in range(12):
            ia, ib, ic = (tri[ti, 0], tri[ti, 1], tri[ti, 2])
            ax = vertices[cid, ia, 0]
            ay = vertices[cid, ia, 1]
            az = vertices[cid, ia, 2]
            e1x = vertices[cid, ib, 0] - ax
            e1y = vertices[cid, ib, 1] - ay
            e1z = vertices[cid, ib, 2] - az
            e2x = vertices[cid, ic, 0] - ax
            e2y = vertices[cid, ic, 1] - ay
            e2z = vertices[cid, ic, 2] - az
            hx = py * e2z - pz * e2y
            hy = pz * e2x - px * e2z
            hz = px * e2y - py * e2x
            det = e1x * hx + e1y * hy + e1z * hz
            if np.abs(np.abs(det) - 1e-08) <= 1e-12:
                near = True
            if not np.abs(det) > 1e-08:
                continue
            inv = 1.0 / det
            u = inv * (-ax * hx - ay * hy - az * hz)
            cx = -ay * e1z + az * e1y
            cy = -az * e1x + ax * e1z
            cz = -ax * e1y + ay * e1x
            v = inv * (px * cx + py * cy + pz * cz)
            t = inv * (e2x * cx + e2y * cy + e2z * cz)
            if np.abs(u + 1e-08) <= 1e-12 or np.abs(v + 1e-08) <= 1e-12 or np.abs(u + v - 1.0 - 1e-08) <= 1e-12 or (np.abs(t - 1e-08) <= 1e-12) or (np.abs(t - 1.0 + 0.002) <= 1e-12):
                near = True
            if u >= -1e-08 and v >= -1e-08 and (u + v <= 1.0 + 1e-08) and (t > 1e-08) and (t < 1.0 - 0.002):
                return (True, near)
    return (False, near)

@njit(cache=True, fastmath=False)
def _state(q, K, image, coords, local, tri, corner_base, center_base, owners):
    R = _rotation(q[:3])
    c_top, s_top = (np.cos(-q[6]), np.sin(-q[6]))
    c_bottom, s_bottom = (np.cos(q[7]), np.sin(q[7]))
    vertices = np.empty((27, 8, 3), np.float64)
    for cid in range(27):
        layer = coords[cid, 2]
        for vi in range(8):
            model = coords[cid] + local[vi]
            if layer > 0.5:
                model = _turn_z(model, c_top, s_top)
            elif layer < -0.5:
                model = _turn_z(model, c_bottom, s_bottom)
            vertices[cid, vi] = _camera(model, R, q)
    uv = np.empty((14, 2), np.float64)
    mask = np.zeros(14, np.bool_)
    near = False
    for ki in range(14):
        if ki < 8:
            raw = corner_base[ki]
            if raw[2] > 0.0:
                model = _turn_z(raw, c_top, s_top)
                ct, st = (c_top, s_top)
            else:
                model = _turn_z(raw, c_bottom, s_bottom)
                ct, st = (c_bottom, s_bottom)
        else:
            raw = center_base[ki - 8]
            model = raw
            ct, st = (1.0, 0.0)
        point = _camera(model, R, q)
        homogeneous = K @ point
        uv[ki, 0] = homogeneous[0] / homogeneous[2]
        uv[ki, 1] = homogeneous[1] / homogeneous[2]
        if not (point[2] > 1e-06 and np.isfinite(uv[ki, 0]) and np.isfinite(uv[ki, 1]) and (0 <= uv[ki, 0] < image[0]) and (0 <= uv[ki, 1] < image[1])):
            continue
        front = False
        if ki < 8:
            for axis in range(3):
                normal = np.zeros(3, np.float64)
                normal[axis] = 1.0 if raw[axis] > 0.0 else -1.0
                rotated = _turn_z(normal, ct, st)
                n_cam = R @ rotated
                if -_dot(n_cam, point) > 1e-08:
                    front = True
                    break
        else:
            n_cam = R @ (raw / np.sqrt(_dot(raw, raw)))
            front = -_dot(n_cam, point) > 1e-08
        if not front:
            continue
        hit, close = _ray_hit(point, vertices, tri, owners[ki])
        near = near or close
        mask[ki] = not hit
    return (uv, mask, near)
