"""Reject stale point-feature caches before fitting the v0.6.7 model."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .dataset_067 import SPLITS, WORK, write_json
from .model_067 import (CONTEXT_FEATURES, MAX_OBSERVATIONS,
                        OBS_FEATURES, TEMPLATE_FEATURES, TEMPLATE_POINTS)


def audit() -> dict:
    out = {"expected_observed_shape": [MAX_OBSERVATIONS, OBS_FEATURES],
           "expected_template_shape": [TEMPLATE_POINTS, TEMPLATE_FEATURES],
           "expected_context_shape": [CONTEXT_FEATURES], "splits": {}}
    for split, spec in SPLITS.items():
        folder = WORK / "artifacts" / "067" / "teacher" / split
        files = sorted(folder.glob("chunk_*.npz"))
        expected = (int(spec["count"]) + 499) // 500
        if len(files) != expected:
            raise RuntimeError(f"Incomplete {split} feature chunks: {len(files)}/{expected}")
        frames, pairs, improved = set(), 0, 0
        for chunk, path in enumerate(files):
            if path.name != f"chunk_{chunk:03d}.npz":
                raise RuntimeError(f"Unexpected feature chunk: {path}")
            with np.load(path, allow_pickle=False) as data:
                n = len(data["observed"])
                expected_shapes = {"observed": (n, MAX_OBSERVATIONS, OBS_FEATURES),
                                   "observed_mask": (n, MAX_OBSERVATIONS),
                                   "projected": (n, TEMPLATE_POINTS, TEMPLATE_FEATURES),
                                   "projected_mask": (n, TEMPLATE_POINTS),
                                   "context": (n, CONTEXT_FEATURES),
                                   "target": (n, 8), "improved": (n,),
                                   "frame_id": (n,), "parent_id": (n,)}
                for name, shape in expected_shapes.items():
                    if data[name].shape != shape:
                        raise RuntimeError(f"Stale feature shape: {path}, {name}={data[name].shape}")
                if not all(np.isfinite(data[name]).all() for name in
                           ("observed", "projected", "context", "target")):
                    raise RuntimeError(f"Nonfinite feature: {path}")
                if (np.any(data["frame_id"] < chunk * 500) or
                        np.any(data["frame_id"] >= min((chunk + 1) * 500,
                                                        int(spec["count"]))) or
                        np.any(data["parent_id"] < 0) or
                        np.any(data["parent_id"] >= 16)):
                    raise RuntimeError(f"Wrong frame or parent index: {path}")
                frames.update(map(int, data["frame_id"]))
                pairs += n
                improved += int(data["improved"].sum())
        expected_frame_ids = set(range(int(spec["count"])))
        if not frames.issubset(expected_frame_ids):
            raise RuntimeError(f"Unexpected trainable frame id in split: {split}")
        row_folder = folder / "rows"
        missing_teacher_rows = [i for i in expected_frame_ids
                                if not (row_folder / f"{i:05d}.json").is_file()]
        if missing_teacher_rows:
            raise RuntimeError(f"Missing raw teacher rows in {split}: {missing_teacher_rows[:5]}")
        out["splits"][split] = {"frames": int(spec["count"]),
                                "trainable_frames": len(frames),
                                "frames_without_trainable_pairs": len(expected_frame_ids - frames),
                                "pairs": pairs,
                                "improved_pairs": improved,
                                "chunks": len(files)}
    write_json(WORK / "artifacts" / "067" / "feature_audit.json", out)
    return out


if __name__ == "__main__":
    print(json.dumps(audit(), ensure_ascii=False))
