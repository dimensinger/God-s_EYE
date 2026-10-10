"""Audit and freeze R0 inputs; this script never writes to legacy trees."""
from __future__ import annotations

import argparse
import json
import os
import platform
from pathlib import Path

import numpy as np

from .baseline import BASE, CONFIG, COORD_IDS, DATA, LIBRARY, TIMING_IDS, fixed_100, read_json, read_jsonl

OUT = Path(__file__).resolve().parents[2] / "artifacts/v0.5.1/run001"


def write_json(path: Path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--gt-self-check", action="store_true")
    args = parser.parse_args()
    observations = read_jsonl(DATA / "observations.jsonl")
    truths = read_jsonl(DATA / "hidden_gt.jsonl")
    lineage = read_jsonl(DATA / "error_lineage.jsonl")
    assert len(observations) == len(truths) == len(lineage) == 500
    assert len({o["frame_key"] for o in observations}) == 500
    for i, (o, gt, lin) in enumerate(zip(observations, truths, lineage)):
        assert o["frame_key"] == gt["frame_key"] == lin["frame_key"], i
        assert o["image_size"] == [1280, 720]
        assert np.allclose(o["K"], [[1920, 0, 640], [0, 1920, 360], [0, 0, 1]], atol=0, rtol=0)
        assert gt["scene"]["cube_side_mm"] == 57.0
        assert gt["scene"]["canonical_cube_side_units"] == 3.0
        dist = np.linalg.norm(gt["scene"]["tvec_gt"]) / 3.0
        assert 5.0 <= dist <= 20.0, (i, dist)
    cfg = read_json(CONFIG)
    assert cfg["distance_range"] == [5.0, 20.0]
    assert cfg["camera"]["image_size"] == [1280, 720]
    assert cfg["camera"]["calibration_focal"] == 1920
    assert cfg["L_ref"] == 3.0
    lib_manifest = read_json(LIBRARY / "manifest.json")
    arrays = {name: np.load(LIBRARY / (name + ".npy"), mmap_mode="r") for name in ("core", "xy", "mask")}
    shapes = {name: list(array.shape) for name, array in arrays.items()}
    assert lib_manifest["count"] == 294912
    assert shapes == {"core": [294912, 6], "xy": [294912, 14, 2], "mask": [294912, 14]}, shapes
    sample = fixed_100()
    assert len(sample) == len(set(sample)) == 100
    historical = []
    for i in range(500):
        row = read_json(BASE / "pose/B" / f"{i:04d}.json")
        assert row["frame_key"] == observations[i]["frame_key"]
        historical.append(bool(row["judgment"]["top16"]))
    assert sum(historical) == 411
    assert sum(historical[i] for i in sample) == 84
    manifest = {
        "version": "R0", "dataset": str(DATA), "library": str(LIBRARY), "config": str(CONFIG),
        "historical_predictions": str(BASE / "pose/B"), "n_frames": 500,
        "frame_keys": [o["frame_key"] for o in observations], "fixed100_indices": list(sample),
        "timing20_indices": list(TIMING_IDS), "coordinate20_indices": list(COORD_IDS),
        "library_shapes": shapes, "reference_top16": 411, "fixed100_top16": 84,
        "cpu": platform.processor(), "platform": platform.platform(),
        "python": platform.python_version(),
        "thread_environment": {key: os.environ.get(key) for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")},
        "gt_self_check": "pending",
    }
    if args.gt_self_check:
        from tools.pose_speedup_v041.axis_adapter import scene_as_z
        from tools.pose_speedup_v041.refine import candidate
        from tools.pose_mixed_joint.judge_cache import MemoJudge
        failures = []
        for i, gt in enumerate(truths):
            q = scene_as_z(gt["scene"])
            prediction = dict(candidates=[candidate(q)])
            judged = MemoJudge(gt)(prediction)
            if not judged["candidates"][0]["pass_all"]:
                failures.append(i)
        manifest["gt_self_check"] = {"passed": 500 - len(failures), "failures": failures}
        assert not failures, failures
    write_json(OUT / "baseline_manifest.json", manifest)
    write_json(OUT / "historical_result.json", {"top16": 411, "top1": 370,
        "success_indices": [i for i, value in enumerate(historical) if value],
        "failure_indices": [i for i, value in enumerate(historical) if not value]})
    print(f"R0 frozen; frames={len(observations)}; library={shapes}; top16={sum(historical)}; GT={manifest['gt_self_check']}", flush=True)


if __name__ == "__main__":
    main()
