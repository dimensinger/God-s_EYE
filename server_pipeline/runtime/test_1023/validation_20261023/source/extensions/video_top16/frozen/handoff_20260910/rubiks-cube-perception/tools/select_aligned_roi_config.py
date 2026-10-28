#!/usr/bin/env python3
"""Apply the frozen B3 selection rules to a completed GT-ROI diagnostic."""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def point_values(entry):
    combined = entry["metrics"]["combined"]
    gt = combined["ground_truth_count"]
    return {
        "pck2": combined["pck_at_2px"],
        "pck5": combined["pck_at_5px"],
        "fp_per_gt": combined["false_positive_count"] / gt if gt else None,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--summary", type=Path, required=True)
    parser.add_argument("--secondary-summary", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("output must not exist")
    report = json.loads(args.summary.read_text(encoding="utf-8"))
    if report.get("status") != "COMPLETED" or report.get("segmentation_loaded") is not False:
        raise ValueError("requires completed no-segmentation diagnostic")
    baseline = point_values(report["results"]["B0_full1024"])
    secondary_report = None
    secondary_baseline = None
    if args.secondary_summary:
        secondary_report = json.loads(args.secondary_summary.read_text(encoding="utf-8"))
        if secondary_report.get("status") != "COMPLETED" or secondary_report.get("segmentation_loaded") is not False:
            raise ValueError("requires completed no-segmentation secondary diagnostic")
        secondary_baseline = point_values(secondary_report["results"]["B0_full1024"])
    candidates = []
    for config_id, entry in report["results"].items():
        if entry["crop_scale"] is None:
            continue
        values = point_values(entry)
        row = {
                "config_id": config_id,
                "crop_scale": entry["crop_scale"],
                "input_size": entry["input_size"],
                **values,
                "delta_pck2_pp": 100 * (values["pck2"] - baseline["pck2"]),
                "delta_pck5_pp": 100 * (values["pck5"] - baseline["pck5"]),
                "delta_fp_per_gt": values["fp_per_gt"] - baseline["fp_per_gt"],
            }
        if secondary_report is not None:
            secondary = point_values(secondary_report["results"][config_id])
            row["secondary"] = {
                **secondary,
                "delta_pck2_pp": 100 * (secondary["pck2"] - secondary_baseline["pck2"]),
                "delta_pck5_pp": 100 * (secondary["pck5"] - secondary_baseline["pck5"]),
                "delta_fp_per_gt": secondary["fp_per_gt"] - secondary_baseline["fp_per_gt"],
            }
        candidates.append(row)
    if not candidates:
        raise ValueError("no GT ROI candidates")

    scale_best = {}
    for row in candidates:
        current = scale_best.get(row["crop_scale"])
        key = (row["pck5"], row["pck2"], -row["input_size"], -row["crop_scale"])
        if current is None or key > current[0]:
            scale_best[row["crop_scale"]] = (key, row)
    selected_scale = max(
        (value[1] for value in scale_best.values()),
        key=lambda row: (row["pck5"], row["pck2"], -row["input_size"], -row["crop_scale"]),
    )["crop_scale"]
    at_scale = sorted(
        (row for row in candidates if row["crop_scale"] == selected_scale),
        key=lambda row: row["input_size"],
    )
    def passes(values):
        return (
            values["delta_pck5_pp"] >= -1.0
            and values["delta_pck2_pp"] >= -2.0
            and values["delta_fp_per_gt"] <= 0.02
        )

    passing = [
        row
        for row in at_scale
        if passes(row) and ("secondary" not in row or passes(row["secondary"]))
    ]
    fallback = not bool(passing)
    if passing:
        selected = passing[0]
    else:
        selected = max(at_scale, key=lambda row: row["input_size"])
    result = {
        "schema": "aligned-roi-b3-selection-v1",
        "source": str(args.summary),
        "baseline": baseline,
        "secondary_baseline": secondary_baseline,
        "rules": {
            "scale": "highest PCK5; tie PCK2, smaller input, smaller scale",
            "size": "smallest meeting thresholds on primary and, when supplied, secondary diagnostic",
            "fallback": "largest tested size at chosen scale",
        },
        "selected_crop_scale": selected_scale,
        "selected_input_size": selected["input_size"],
        "selection_candidate": selected,
        "fallback_used": fallback,
        "all_candidates": candidates,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
