"""Frozen v0.5.1 inputs and a small observation-only R0 adapter.

Set POSE_V041_CONFIG before importing the legacy modules.  The library and
configuration are explicit members of Context, so callers cannot silently
switch either resource while comparing implementations.
"""
from __future__ import annotations

import json
import os
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path

GODSEYE = Path(__file__).resolve().parents[3]
OLD = GODSEYE / "research_pose_v041_20260927"
BASE = GODSEYE / "research_pose_v0421_20260927/artifacts/20260927_run001/S5_continuous_full"
DATA = OLD / "inputs/size_trial500_d5_20_57mm_f1920"
LIBRARY = Path(os.environ.get('GODSEYE_TOP16_LIBRARY', BASE / "Msobol294912"))
CONFIG = OLD / "configs/pose_speedup_v041/f1920_coarse.json"
TIMING_IDS = (17, 66, 68, 91, 94, 95, 97, 103, 108, 112, 134, 147, 159, 243, 274, 373, 396, 399, 409, 443)
COORD_IDS = (121, 174, 180, 204, 212, 237, 261, 301, 307, 343, 362, 392, 403, 409, 425, 436, 445, 464, 474, 495)


@dataclass(frozen=True)
class Context:
    library: Path = LIBRARY
    config: Path = CONFIG

    def __post_init__(self):
        if self.library.resolve() != LIBRARY.resolve() or self.config.resolve() != CONFIG.resolve():
            raise ValueError("R0 context requires the frozen library and configuration")


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def read_jsonl(path: Path):
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def fixed_100() -> tuple[int, ...]:
    return tuple(read_json(BASE / "pose/manifest.json")["sample_indices"])


def prepare_legacy_config() -> None:
    previous = os.environ.get("POSE_V041_CONFIG")
    if previous is not None and Path(previous).resolve() != CONFIG.resolve():
        raise RuntimeError(f"Legacy config already loaded from another location: {previous}")
    os.environ["POSE_V041_CONFIG"] = str(CONFIG)


def canonical_reference_input(observation: dict, quantum_px: float = 1e-8) -> dict:
    """Round only pixel coordinates in a reference-camera observation.

    Both the native image and a known affine transform restored to the
    reference camera must pass through this same function.  The final pose is
    never quantized.  This is an R1 experiment and is not part of R0.
    """
    if quantum_px not in (1e-8, 1e-7):
        raise ValueError("Only the two predeclared pixel steps are allowed")
    out = deepcopy(observation)
    if out["image_size"] != [1280, 720]:
        raise ValueError("Restore the known camera transform before canonicalization")
    if out["K"] != [[1920.0, 0.0, 640.0], [0.0, 1920.0, 360.0], [0.0, 0.0, 1.0]]:
        raise ValueError("Reference calibration required")
    def quantize(values):
        return [float(round(float(value) / quantum_px) * quantum_px) for value in values]
    for box in out.get("observed_rois", []):
        for name in ("roi", "box_xyxy"):
            if name in box:
                box[name] = quantize(box[name])
        for points in box.get("points", {}).values():
            for point in points:
                point["xy_full"] = quantize(point["xy_full"])
    return out


def select(observation: dict, context: Context):
    prepare_legacy_config()
    from tools.pose_speedup_v041.coverage import select_B
    return select_B(observation, context.library)


def refine(observation: dict, starts: list, context: Context):
    prepare_legacy_config()
    from tools.pose_speedup_v041.refine import solve_starts
    return solve_starts(observation, starts, read_json(context.config))
