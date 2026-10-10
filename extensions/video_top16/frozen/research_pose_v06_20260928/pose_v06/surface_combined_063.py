"""Experimental positive-depth bound on top of v0.6.2 geometry.

The v0.6.2 compiled projection/visibility and derivative code remain intact.
Only a mathematically sufficient SurfaceGuard acceptance case is added.
Global patching here is for isolated single-process measurement only. A final
solver must accept the guard factory as an explicit dependency and be reentrant.
"""
from __future__ import annotations

from contextlib import contextmanager
from unittest.mock import patch

from modules.v056 import batch_pose
from pose_v06.geometry_063 import FastSurfaceGuard
from pose_v06.native_solver import adjust as adjust_compiled


@contextmanager
def fast_surface_enabled():
    with patch.object(batch_pose, 'SurfaceGuard', FastSurfaceGuard):
        yield


def adjust(observation: dict, starts: list, cfg: dict, *, batch_settings: dict,
           compile_jacobian: bool = True):
    with fast_surface_enabled():
        return adjust_compiled(observation, starts, cfg,
                               batch_settings=batch_settings,
                               compile_jacobian=compile_jacobian)
