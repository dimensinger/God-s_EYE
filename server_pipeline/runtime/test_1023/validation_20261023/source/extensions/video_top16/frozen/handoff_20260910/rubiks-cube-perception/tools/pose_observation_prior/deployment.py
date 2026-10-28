"""Load the frozen frontend's canonical preprocessing and decode functions.

No preprocessing maths is copied here.  Both offline inference and tests call
the exact module used for the frozen CPU evaluation contract.
"""
from __future__ import annotations

import importlib.util
from pathlib import Path
from types import ModuleType


CANONICAL_RELATIVE = Path(
    "artifacts/a192_accuracy_speed_kptr1/_tools/eval_points_cpu.py"
)


def load_canonical_frontend(godseye_root: str | Path) -> ModuleType:
    path = Path(godseye_root) / CANONICAL_RELATIVE
    if not path.is_file():
        raise FileNotFoundError(f"canonical frontend module not found: {path}")
    spec = importlib.util.spec_from_file_location("godseye_frozen_frontend", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot import canonical frontend module: {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    required = (
        "letterbox", "decode_l192_locator", "restore_boxes", "deployed_roi",
        "crop_resize", "decode_point_output", "deduplicate_points",
    )
    missing = [name for name in required if not hasattr(module, name)]
    if missing:
        raise AttributeError(f"canonical frontend misses: {missing}")
    return module
