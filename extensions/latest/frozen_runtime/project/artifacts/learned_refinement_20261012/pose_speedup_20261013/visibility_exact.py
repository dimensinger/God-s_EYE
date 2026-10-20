"""Allocation-only exact visibility candidate, isolated from frozen sources.

The scalar vertex builder removes 576 temporary three-element arrays per state
(216 coordinate sums, 144 layer rotations and 216 camera outputs). It preserves
all float64 expressions and their evaluation order within each coordinate. The
keypoint, projection, normal, owner, triangle and boundary paths below remain
source-identical to fast_geometry_kernel._state; all original compiled helpers
are reused. No fastmath, geometry pruning or visibility approximation is used.

Numerical parity and warmed performance must be checked before adoption.
"""
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from model import geom
from numba import njit
from fast_geometry_kernel import _rotation, _camera, _turn_z, _dot, _ray_hit


@njit(cache=True, fastmath=False)
def _vertices_scalar(q, R, coords, local, c_top, s_top, c_bottom, s_bottom):
    """Keep original cid/vi/j/k order without allocating intermediate vectors."""
    vertices = np.empty((27, 8, 3), np.float64)
    for cid in range(27):
        layer = coords[cid, 2]
        for vi in range(8):
            mx = coords[cid, 0] + local[vi, 0]
            my = coords[cid, 1] + local[vi, 1]
            mz = coords[cid, 2] + local[vi, 2]
            if layer > 0.5:
                x = c_top * mx - s_top * my
                y = s_top * mx + c_top * my
            elif layer < -0.5:
                x = c_bottom * mx - s_bottom * my
                y = s_bottom * mx + c_bottom * my
            else:
                x, y = mx, my
            for j in range(3):
                # _camera starts from translation, then adds k=0,1,2 in order.
                value = q[3 + j]
                value += R[j, 0] * x
                value += R[j, 1] * y
                value += R[j, 2] * mz
                vertices[cid, vi, j] = value
    return vertices


@njit(cache=True, fastmath=False)
def _state(q, K, image, coords, local, tri, corner_base, center_base, owners):
    R = _rotation(q[:3])
    c_top, s_top = (np.cos(-q[6]), np.sin(-q[6]))
    c_bottom, s_bottom = (np.cos(q[7]), np.sin(q[7]))
    vertices = _vertices_scalar(q, R, coords, local, c_top, s_top,
                                c_bottom, s_bottom)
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


def q_visible(q, K):
    """The original model wrapper with only the compiled state binding changed."""
    return _state(q, np.asarray(K, dtype=float), np.array([1920, 1080.]),
                  *[geom.C[k] for k in ('COORDS', 'LOCAL', 'TRI', 'CORNERS',
                                        'CENTERS', 'OWNERS')])[1]
