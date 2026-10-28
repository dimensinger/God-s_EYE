"""Validate final v0.5 quality, coordinate and timing files without solving poses.

The solver must first produce every artifact. This audit intentionally accepts
no subset option and never changes a judgment or fills missing frame rows.
"""
from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path


def _read_jsonl(path: Path):
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def _read_csv(path: Path):
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _frame_map(rows, *, expected=500):
    ids = [int(row["frame_index"]) for row in rows]
    if len(ids) != expected or sorted(ids) != list(range(expected)):
        raise ValueError(f"Expected precisely frames 0..{expected-1}; received {len(ids)} rows")
    return {int(row["frame_index"]): row for row in rows}


def _quantile(values, fraction):
    ordered = sorted(float(x) for x in values)
    if not ordered or any(x < 0 or x != x for x in ordered):
        raise ValueError("Missing or invalid times")
    location = (len(ordered) - 1) * fraction
    lo = int(location)
    blend = location - lo
    return ordered[lo] * (1 - blend) + ordered[min(lo + 1, len(ordered)-1)] * blend


def summarize(results: Path, latency: Path, coordinates: Path, reference: Path):
    predictions = _frame_map(_read_jsonl(results))
    reference_rows = {}
    for i in range(500):
        path = reference / f"{i:04d}.json"
        reference_rows[i] = json.loads(path.read_text(encoding="utf-8"))
    success = {i for i, row in predictions.items() if row["judgment"]["top16"] is True}
    top1 = sum(row["judgment"]["top1"] is True for row in predictions.values())
    baseline = {i for i, row in reference_rows.items() if row["judgment"]["top16"] is True}
    if len(baseline) != 411:
        raise ValueError(f"R0 reference changed: {len(baseline)} successes")
    for i, row in predictions.items():
        if row.get("frame_key") != reference_rows[i]["frame_key"]:
            raise ValueError(f"Frame key mismatch at {i}")
        count = len(row["prediction"]["candidates"])
        if count > 16 or count < 0 or count != int(row["judgment"]["candidates"]):
            raise ValueError(f"Invalid candidate count at {i}")

    timing_rows = _read_csv(latency)
    groups = defaultdict(dict)
    for row in timing_rows:
        run, frame = int(row["run"]), int(row["frame_index"])
        if run not in (1, 2, 3) or frame in groups[run]:
            raise ValueError(f"Duplicate or invalid timing row: run {run}, frame {frame}")
        groups[run][frame] = float(row["total_ms"])
    if len(timing_rows) != 1500 or any(set(groups[run]) != set(range(500)) for run in (1, 2, 3)):
        raise ValueError("Timing must contain every frame in each of three runs")
    timings = {str(run): {
        "p50_ms": _quantile(groups[run].values(), .5),
        "p95_ms": _quantile(groups[run].values(), .95),
        "max_ms": max(groups[run].values()),
    } for run in (1, 2, 3)}

    coordinate_rows = _read_csv(coordinates)
    expected_coordinates = {(i, mode) for i in
        (121, 174, 180, 204, 212, 237, 261, 301, 307, 343, 362, 392, 403, 409, 425, 436, 445, 464, 474, 495)
        for mode in ("half", "double", "crop_pad")}
    keys = [(int(row["frame_index"]), row["transform"]) for row in coordinate_rows]
    if len(keys) != 60 or set(keys) != expected_coordinates:
        raise ValueError("Coordinate audit requires the original 60 unique checks")
    def passed(row):
        return (float(row["input_error_px"]) <= 1e-8
                and row["template_ids_equal"].lower() == "true"
                and float(row["max_parameter_difference"]) <= 1e-6
                and row["judgment_equal"].lower() == "true")
    coordinate_passed = sum(passed(row) for row in coordinate_rows)
    return {
        "quality": {"top1": top1, "top16": len(success), "n": 500,
                    "gained_vs_r0": sorted(success-baseline), "lost_vs_r0": sorted(baseline-success)},
        "timing": timings,
        "coordinates": {"passed": coordinate_passed, "n": 60},
        "accepted": len(success) >= 376 and coordinate_passed == 60
                    and all(row["p95_ms"] < 100.0 for row in timings.values()),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--latency", type=Path, required=True)
    parser.add_argument("--coordinates", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = summarize(args.results, args.latency, args.coordinates, args.reference)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False))


if __name__ == "__main__":
    main()
