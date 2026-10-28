"""Explicit, reentrant composition of the v0.6 pose components.

The online method accepts one observation. Hidden GT is never loaded here.
All optional parts are supplied to a private copy of the v0.5.6 dispatcher;
the historical modules are never patched or edited.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter

from modules.v057.composition import SelectionOptions, select_composed
from tools.pose_speedup_v05.baseline import (
    CONFIG, Context, canonical_reference_input, prepare_legacy_config,
)
from tools.pose_speedup_v05.lookup_v053 import ReverseLookupIndex

from .batch_pose_066 import Components, solve_starts_batch
from .intrinsics_adapter import reference_observation

OPTIONS = SelectionOptions(lookup=True, geometry_cache=True, lazy_assignment=True)


@dataclass(frozen=True)
class Options:
    compiled_geometry: bool = False
    fast_surface: bool = False
    skip_boundary_probe: bool = False
    fused_lookup: bool = False


class Pipeline:
    """Loaded resources are instance-owned; calls do not alter module state."""

    @classmethod
    def from_final_config(cls, config_path: str | Path):
        setup = json.loads(Path(config_path).read_text(encoding="utf-8"))
        return cls(setup["reference_config"], Options(**setup["options"]))

    def __init__(self, reference_config: str | Path, options: Options = Options()):
        self.reference_config = Path(reference_config).resolve()
        setup = json.loads(self.reference_config.read_text(encoding="utf-8"))
        if (setup.get("input_contract") != "R1" or setup.get("frames") != 500
                or setup.get("max_candidates") != 16 or setup.get("online_uses_gt")
                or setup.get("threads") != 1):
            raise ValueError("Expected the frozen v0.5.7 R1 single-thread setup")
        prepare_legacy_config()
        self.context = Context()
        self.pose_cfg = json.loads(Path(CONFIG).read_text(encoding="utf-8"))
        self.batch_cfg = json.loads((Path(__file__).resolve().parents[2] / setup["batch_settings"]).read_text(encoding="utf-8"))
        self.batch_cfg["boundary_probe"] = (
            self.batch_cfg["boundary_probe"] and not options.skip_boundary_probe)
        self.options = options
        if options.fused_lookup:
            from .selection_065 import FusedLookupIndex
            index_type = FusedLookupIndex
        else:
            index_type = ReverseLookupIndex
        started = perf_counter()
        self.index = index_type(self.context.library)
        self.index_build_ms = (perf_counter() - started) * 1000.0
        geometry_factory = None
        jacobian_fn = None
        guard_factory = None
        if options.compiled_geometry:
            from .native_solver import CompiledPoseCache
            from module062.compiled_core import frozen_residual_and_jacobian
            geometry_factory = CompiledPoseCache
            jacobian_fn = frozen_residual_and_jacobian
        if options.fast_surface:
            from .geometry_063 import FastSurfaceGuard
            guard_factory = FastSurfaceGuard
        original = Components()
        self.components = Components(
            geometry_factory=geometry_factory or original.geometry_factory,
            surface_guard_factory=guard_factory or original.surface_guard_factory,
            jacobian_fn=jacobian_fn or original.jacobian_fn,
        )

    def infer(self, observation: dict):
        started = perf_counter()
        current = canonical_reference_input(reference_observation(observation))
        converted = perf_counter()
        starts, selection = select_composed(
            current, self.context, OPTIONS, index=self.index)
        selected = perf_counter()
        prediction = solve_starts_batch(
            current, starts, self.pose_cfg,
            batch_settings=self.batch_cfg, components=self.components)
        finished = perf_counter()
        return prediction, selection, {
            "input_ms": (converted - started) * 1000.0,
            "select_ms": (selected - converted) * 1000.0,
            "adjust_ms": (finished - selected) * 1000.0,
            "output_ms": 0.0,
            "total_ms": (finished - started) * 1000.0,
        }

    def offline_teacher_states(self, observation: dict):
        """Return every start's adjusted state for offline supervision only."""
        current = canonical_reference_input(reference_observation(observation))
        starts, selection = select_composed(
            current, self.context, OPTIONS, index=self.index)
        prediction = solve_starts_batch(
            current, starts, self.pose_cfg, batch_settings=self.batch_cfg,
            components=self.components, return_teacher_states=True)
        return selection, prediction['teacher_states']
