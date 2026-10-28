"""v0.6.2 isolated compiled-geometry candidate for the frozen R1 adjuster.

The complete-loop implementation is still under study.  This explicit wrapper
only swaps the exact-pose cache's projection plus self-visibility calculation;
all matching, safety checks, optimization and final ranking remain v0.5.7.
Callers must identify this as a component experiment, not a compiled solver.
"""
from __future__ import annotations

from contextlib import contextmanager
from unittest.mock import patch

import numpy as np

from module062.compiled_core import frozen_residual_and_jacobian, state
from modules.v056 import batch_pose
from modules.v056.geometry_cache import ExactPoseCache
from tools.pose_speedup_v041.geometry import project, visible


class CompiledPoseCache(ExactPoseCache):
    fallback_count = 0

    def get(self, q: np.ndarray):
        state_q = np.asarray(q, dtype=np.float64)
        key = state_q.tobytes()
        value = self.saved.get(key)
        if value is not None:
            self.hits += 1
            return value
        uv, mask, near = state(state_q, self.data["K"], self.data["image"])
        # The old scalar path defines threshold behavior.  Keep it on every
        # detected triangle threshold and at Rodrigues' singular locations.
        angle = np.linalg.norm(state_q[:3])
        if near or angle < 1e-7 or abs(angle - np.pi) < 1e-7:
            uv = project(state_q, self.data["K"])[0]
            mask = visible(state_q, self.data["K"], self.data["image"])
            self.fallback_count += 1
        value = (uv, mask)
        self.saved[key] = value
        self.misses += 1
        return value


@contextmanager
def _compiled_geometry(*, compile_jacobian: bool):
    # Narrow patch scope permits same-process paired comparisons; no V5 file
    # or shared global stays changed after the candidate returns.
    with patch.object(batch_pose, "ExactPoseCache", CompiledPoseCache):
        if compile_jacobian:
            with patch.object(batch_pose, "frozen_residual_and_jacobian",
                              frozen_residual_and_jacobian):
                yield
        else:
            yield


def adjust(observation: dict, starts: list, cfg: dict, *, batch_settings: dict,
           compile_jacobian: bool = False):
    with _compiled_geometry(compile_jacobian=compile_jacobian):
        result = batch_pose.solve_starts_batch(
            observation, starts, cfg, batch_settings=batch_settings)
    return result
