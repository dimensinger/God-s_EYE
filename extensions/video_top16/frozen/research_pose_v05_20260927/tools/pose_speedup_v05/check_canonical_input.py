"""Check pixel-only input normalization before any expensive pose solve."""
from __future__ import annotations

import csv
import os
from pathlib import Path

import numpy as np

from .baseline import COORD_IDS, DATA, canonical_reference_input, read_jsonl

OUT = Path(__file__).resolve().parents[2] / "artifacts/v0.5.1/run001"


def coordinates(observation):
    values = []
    for box in observation.get("observed_rois", []):
        values.extend(box["roi"])
        for name in ("vertex", "center"):
            for p in box.get("points", {}).get(name, []):
                values.extend(p["xy_full"])
    return np.asarray(values)


def main():
    from tools.pose_speedup_v042.reference import adapt, affine, transformed
    from tools.pose_speedup_v041.refine import input_points
    observations = read_jsonl(DATA / "observations.jsonl")
    rows = []
    for i in COORD_IDS:
        native = observations[i]
        for transform_name, A, image in (
            ("half", affine(.5, .5), [640, 360]),
            ("double", affine(2, 2), [2560, 1440]),
            ("crop_pad", affine(1, 1, -100, 30), [1180, 750]),
        ):
            restored = adapt(transformed(native, A, image), A)
            raw_error = np.max(np.abs(coordinates(native) - coordinates(restored)), initial=0)
            for step in (1e-8, 1e-7):
                original = canonical_reference_input(native, step)
                replayed = canonical_reference_input(restored, step)
                left = coordinates(original)
                right = coordinates(replayed)
                left_data, left_status = input_points(original)
                right_data, right_status = input_points(replayed)
                consumed_equal = left_status == right_status and all(np.array_equal(left_data[key], right_data[key])
                    for key in ("xy", "kind", "weight", "K", "roi")) and left_data["image"] == right_data["image"]
                rows.append(dict(frame_index=i, transform=transform_name, quantum_px=step,
                    raw_max_px=raw_error, equal_after_rounding=np.array_equal(left, right),
                    max_after_rounding_px=np.max(np.abs(left-right), initial=0),
                    consumed_input_equal=consumed_equal))
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / "canonical_input_check.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys()); writer.writeheader(); writer.writerows(rows)
    for step in (1e-8, 1e-7):
        part = [r for r in rows if r["quantum_px"] == step]
        print(step, sum(r["equal_after_rounding"] for r in part), len(part),
              sum(r["consumed_input_equal"] for r in part),
              [r["frame_index"] for r in part if not r["consumed_input_equal"]])


if __name__ == "__main__":
    main()
