"""Exact source ray/triangle loop; no trigonometry or BLAS arithmetic is changed.

The function body is AST-identical to the frozen scalar source. Keep owner,
triangle order, early exit, thresholds and near flags unchanged.
"""
import numpy as np
from numba import njit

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
