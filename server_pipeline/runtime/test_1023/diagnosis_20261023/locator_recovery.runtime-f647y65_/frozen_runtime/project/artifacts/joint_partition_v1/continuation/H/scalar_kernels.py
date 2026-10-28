"""Source-identical scalar helper loops; no trig, BLAS or fast-math changes."""
import numpy as np
from numba import njit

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
def _dot(a, b):
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
