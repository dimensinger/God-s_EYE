"""Per-frame exact-pose projection and visibility cache for v0.5.6.

Only the same eight float64 state may reuse a result. This never infers the
visibility of a nearby trial pose from a previous state.
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import linear_sum_assignment

from tools.pose_speedup_v041.coarse import rho as coarse_rho, scale
from tools.pose_speedup_v041.geometry import project, visible
from tools.pose_speedup_v041.refine import rho as strict_rho


class ExactPoseCache:
    def __init__(self, data: dict):
        self.data = data
        self.saved = {}
        self.hits = 0
        self.misses = 0

    def get(self, q: np.ndarray):
        state = np.asarray(q, dtype=np.float64)
        key = state.tobytes()
        value = self.saved.get(key)
        if value is None:
            value = (project(state, self.data['K'])[0],
                     visible(state, self.data['K'], self.data['image']))
            self.saved[key] = value
            self.misses += 1
        else:
            self.hits += 1
        return value

    def assign(self, q: np.ndarray, phase: str, cfg: dict):
        uv, mask = self.get(q)
        data = self.data
        n = len(data['xy'])
        distance = np.linalg.norm(data['xy'][:, None] - uv[None], axis=-1)
        kind_ok = data['kind'][:, None] == (np.arange(14) >= 8)[None, :]
        cost = np.full((n, 14 + n), 1e6)
        if phase == 'strict':
            good = kind_ok & mask[None, :] & (distance <= 40.)
            cost[:, :14] = np.where(good, strict_rho(distance) * data['weight'][:, None], 1e6)
            penalty = strict_rho(20.) * data['weight']
        elif phase == 'coarse':
            settings = cfg['coarse']
            roi_scale = scale(data)
            d = distance / roi_scale
            good = kind_ok & mask[None, :] & (d <= settings['radius_roi'])
            cost[:, :14] = np.where(
                good, coarse_rho(d, settings['sigma_roi']) * data['weight'][:, None], 1e6)
            penalty = coarse_rho(settings['unmatched_roi'],
                                 settings['sigma_roi']) * data['weight']
        else:
            raise ValueError(phase)
        cost[np.arange(n), 14 + np.arange(n)] = penalty
        rows, columns = linear_sum_assignment(cost)
        slots = np.full(n, -1, int)
        slots[rows[columns < 14]] = columns[columns < 14]
        return float(cost[rows, columns].sum() / max(n, 1)), slots, int((slots >= 0).sum())
