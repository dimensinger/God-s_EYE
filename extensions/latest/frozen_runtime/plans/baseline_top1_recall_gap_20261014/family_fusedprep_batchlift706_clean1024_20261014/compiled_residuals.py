"""Fixed s/t typed nearest-point residuals. No fastmath, parallelism or reordering."""
import numpy as np
from numba import njit

@njit(cache=True, fastmath=False)
def fixed_residuals(points, types, obs, kinds, scales, translations):
    result = np.empty((len(points), len(obs)), dtype=np.float64)
    for h in range(len(points)):
        for r in range(len(obs)):
            best = np.inf
            for c in range(10):
                if kinds[r] == types[h, c]:
                    px = scales[h] * points[h, c, 0] + translations[h, 0]
                    py = scales[h] * points[h, c, 1] + translations[h, 1]
                    dx = obs[r, 0] - px
                    dy = obs[r, 1] - py
                    value = dx * dx + dy * dy
                    if np.isnan(value) or value < best:
                        best = value
            result[h, r] = best
    return result
