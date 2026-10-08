"""Run the actual composed R1 pipeline on all 60 camera-coordinate changes."""
from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np

from tools.pose_speedup_v05.baseline import (COORD_IDS, DATA,
                                            canonical_reference_input,
                                            read_json, read_jsonl)
from tools.pose_speedup_v05.check_canonical_input import coordinates
from tools.pose_speedup_v042.reference import adapt, affine, transformed
from .final_runner import HERE, OUT, Pipeline, _write

RUN_DIR = OUT / "final_r1/coordinate_actual"
TRANSFORMS = (("half", affine(.5, .5), [640, 360]),
              ("double", affine(2, 2), [2560, 1440]),
              ("crop_pad", affine(1, 1, -100, 30), [1180, 750]))


def _vector(pose):
    return np.asarray(pose["rvec"] + pose["tvec"] +
                      [pose["theta1_deg"], pose["theta2_deg"]], dtype=np.float64)


def _one(pipeline, observation, truth):
    prediction, selection, timing = pipeline.infer(observation)
    from tools.pose_speedup_v041.full500 import judge_until_hit
    judgment = judge_until_hit(prediction, truth)
    return dict(prediction=prediction, selection=selection,
                judgment=judgment, diagnostic_ms=timing["total_ms"])


def main():
    pipeline = Pipeline(HERE / "final_config_R1_draft.json")
    observations = read_jsonl(DATA / "observations.jsonl")
    truths = read_jsonl(DATA / "hidden_gt.jsonl")
    rows = []
    for count, frame in enumerate(COORD_IDS, 1):
        base = observations[frame]
        native_path = RUN_DIR / f"{frame:04d}_native.json"
        native = read_json(native_path) if native_path.exists() else None
        if native is None:
            native = _one(pipeline, base, truths[frame])
            _write(native_path, native)
        for name, A, image in TRANSFORMS:
            row_path = RUN_DIR / f"{frame:04d}_{name}.json"
            if row_path.exists():
                record = read_json(row_path)
            else:
                changed = adapt(transformed(base, A, image), A)
                normalized_native = canonical_reference_input(base)
                normalized_changed = canonical_reference_input(changed)
                from tools.pose_speedup_v041.refine import input_points
                left_input, left_state = input_points(normalized_native)
                right_input, right_state = input_points(normalized_changed)
                left_xy = coordinates(normalized_native)
                right_xy = coordinates(normalized_changed)
                input_error = float(np.max(np.abs(left_xy-right_xy), initial=0.0))
                consumed_equal = left_state == right_state and all(
                    np.array_equal(left_input[key], right_input[key])
                    for key in ("xy", "kind", "weight", "K", "roi")) and left_input["image"] == right_input["image"]
                current = _one(pipeline, changed, truths[frame])
                left = native["prediction"]["candidates"]
                right = current["prediction"]["candidates"]
                same_count = len(left) == len(right)
                error = max((float(np.max(np.abs(_vector(a)-_vector(b))))
                             for a,b in zip(left,right)), default=0.0) if same_count else float("inf")
                record = dict(frame_index=frame, transform=name,
                              input_error_px=input_error if consumed_equal else float("inf"),
                              template_ids_equal=current["selection"]["template_ids"] ==
                                                 native["selection"]["template_ids"],
                              max_parameter_difference=error,
                              judgment_equal=current["judgment"]["top16"] ==
                                             native["judgment"]["top16"],
                              candidate_count_equal=same_count,
                              native_top16=native["judgment"]["top16"],
                              changed_top16=current["judgment"]["top16"])
                _write(row_path, record)
            rows.append(record)
            if not (record["input_error_px"] <= 1e-8 and record["template_ids_equal"]
                    and record["candidate_count_equal"] and
                    record["max_parameter_difference"] <= 1e-6 and record["judgment_equal"]):
                raise AssertionError(f"Composed coordinate check failed at {frame}/{name}: {row_path}")
        print(f"composed coordinates: {count}/20 scenes, {len(rows)}/60 transforms", flush=True)
    path = OUT / "final_r1/coordinate_checks.csv"
    temp = path.with_suffix(".tmp")
    with temp.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=tuple(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    temp.replace(path)
    print(json.dumps(dict(n=len(rows), passed=len(rows), source="actual composed R1 pipeline")))


if __name__ == "__main__":
    main()
