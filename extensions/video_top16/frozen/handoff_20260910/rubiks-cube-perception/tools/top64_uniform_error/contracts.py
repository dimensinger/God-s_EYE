from __future__ import annotations
import json
from pathlib import Path
import numpy as np

CONDITIONS = ("C0", "D1", "D3", "D5", "B5", "E_loc", "E_joint", "Count_stress")
SPLITS = {"smoke": (16, 2026091400), "dev": (128, 2026100000), "test": (512, 2026200000)}

def write_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2), encoding="utf-8")

def append_jsonl(stream, value) -> None:
    stream.write(json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(",", ":")) + "\n")
    stream.flush()

def points(value, name: str) -> np.ndarray:
    result = np.asarray(value, dtype=np.float64).reshape(-1, 2)
    if not np.all(np.isfinite(result)):
        raise ValueError(f"{name} contains nonfinite coordinates")
    return result

def validate_observation(record: dict) -> None:
    if set(record) != {"frame_key", "K", "image_size", "vertices_xy", "centers_xy", "timestamp_s"}:
        raise ValueError("observation schema or GT isolation violation")
    K = np.asarray(record["K"], dtype=np.float64)
    if K.shape != (3, 3) or not np.all(np.isfinite(K)) or K[0, 0] <= 0 or K[1, 1] <= 0 or abs(K[2, 2]) < 1e-12:
        raise ValueError("invalid camera matrix")
    size = np.asarray(record["image_size"], dtype=int)
    if size.shape != (2,) or np.any(size <= 0):
        raise ValueError("invalid image size")
    points(record["vertices_xy"], "vertices"), points(record["centers_xy"], "centers")
