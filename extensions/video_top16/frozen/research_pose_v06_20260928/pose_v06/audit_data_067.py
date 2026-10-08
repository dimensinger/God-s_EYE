"""Final split-level audit for the optional model's synthetic geometry."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .dataset_067 import (CHUNK_SIZE, INDEPENDENT_COUNT,
                          INDEPENDENT_GEOMETRY_SEED_FIRST, OUT, SPLITS, WORK,
                          read_development_seeds, verify_disjoint, write_json)


def read_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def audit() -> dict:
    result = {"planned_seed_sets": verify_disjoint(), "splits": {}}
    all_keys: set[str] = set()
    all_seeds: set[int] = set(read_development_seeds())
    all_seeds.update(range(INDEPENDENT_GEOMETRY_SEED_FIRST,
                           INDEPENDENT_GEOMETRY_SEED_FIRST + INDEPENDENT_COUNT))
    for split, spec in SPLITS.items():
        count = int(spec["count"])
        root = OUT / split
        rows = 0
        keys: set[str] = set()
        seeds: set[int] = set()
        distances = []
        missing, extra = 0, 0
        for chunk in range((count + CHUNK_SIZE - 1) // CHUNK_SIZE):
            folder = root / f"chunk_{chunk:03d}"
            triple = [read_jsonl(folder / name) for name in
                      ("observations.jsonl", "hidden_gt.jsonl", "error_lineage.jsonl")]
            expected = min(CHUNK_SIZE, count - chunk * CHUNK_SIZE)
            if any(len(group) != expected for group in triple):
                raise RuntimeError(f"Wrong count: {folder}")
            obs, gt, lineage = triple
            for local in range(expected):
                global_id = chunk * CHUNK_SIZE + local
                key = f"v067_{split}:{global_id:05d}"
                if any(group[local]["frame_key"] != key for group in triple):
                    raise RuntimeError(f"Frame key mismatch: {folder}, {local}")
                scene = gt[local]["scene"]
                seed = int(scene["seed"])
                if seed != int(spec["geometry_seed_first"]) + global_id:
                    raise RuntimeError(f"Raw geometry seed mismatch: {key}")
                if seed in all_seeds or seed in seeds:
                    raise RuntimeError(f"Geometry seed reused: {key}")
                if key in all_keys or key in keys:
                    raise RuntimeError(f"Frame key reused: {key}")
                if not (scene["width"] == 1280 and scene["height"] == 720 and
                        scene["cube_side_mm"] == 57.0 and
                        np.isclose(scene["K"][0][0], 1920.) and
                        np.isclose(scene["K"][1][1], 1920.)):
                    raise RuntimeError(f"Camera or cube size mismatch: {key}")
                distance = float(np.linalg.norm(scene["tvec_gt"]) / 3.0)
                if not 5. <= distance <= 20.:
                    raise RuntimeError(f"Distance outside [5,20]: {key}")
                for kind in ("center", "vertex"):
                    missing += len(lineage[local]["kinds"][kind]["missing_indices"])
                    extra += len(lineage[local]["kinds"][kind]["extras"])
                keys.add(key); seeds.add(seed); distances.append(distance)
                rows += 1
        if rows != count:
            raise RuntimeError(f"Wrong split count: {split}={rows}")
        all_keys.update(keys); all_seeds.update(seeds)
        result["splits"][split] = {"frames": rows, "unique_frame_keys": len(keys),
                                    "unique_geometry_seeds": len(seeds),
                                    "distance_min": min(distances),
                                    "distance_max": max(distances),
                                    "missing_points": missing,
                                    "extra_points": extra}
    write_json(WORK / "artifacts" / "067" / "data_audit.json", result)
    return result


if __name__ == "__main__":
    print(json.dumps(audit(), ensure_ascii=False))
