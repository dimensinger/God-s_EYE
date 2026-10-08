#!/usr/bin/env python3
"""Decode cached A192 heatmaps over a fixed val300 threshold grid."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tools.evaluate_a192_points_cpu import aggregate, decode_a192, map_a192_points, score
from tools.evaluate_cube_cascade import deduplicate_points


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("output must be new")
    rows = [json.loads(line) for line in args.rows.read_text(encoding="utf-8").splitlines() if line.strip()]
    records = {str(r["sample_id"]): r for r in (
        json.loads(line) for line in args.manifest.read_text(encoding="utf-8").splitlines() if line.strip())}
    values = (0.10, 0.20, 0.25, 0.30, 0.40, 0.50)
    candidates = []
    for center_threshold in values:
        for vertex_threshold in values:
            per_frame = []
            for row in rows:
                raw_path = args.rows.parent / row["a192_raw_file"]
                raw = np.load(raw_path)
                points = []
                for meta in row["a192_raw_rois"]:
                    heat = raw[meta["heat_key"]]
                    offset = raw[meta["offset_key"]]
                    decoded = decode_a192(heat, offset, min(center_threshold, vertex_threshold))
                    decoded = [p for p in decoded if p["confidence"] >= (
                        center_threshold if p["kind"] == "center" else vertex_threshold)]
                    points.extend(map_a192_points(
                        decoded, np.asarray(meta["low"], float), np.asarray(meta["high"], float), meta["crop_id"]))
                points = deduplicate_points(points, 2.0)
                per_frame.append({
                    "sample_id": row["sample_id"],
                    "points": points,
                    "metrics": score(records[str(row["sample_id"])], points),
                })
            metrics = aggregate([item["metrics"] for item in per_frame])
            candidates.append({
                "center_threshold": center_threshold,
                "vertex_threshold": vertex_threshold,
                "metrics": metrics,
                "per_frame": per_frame,
            })
    def key(item):
        combined = item["metrics"]["combined"]
        center = item["metrics"]["center"]
        return (combined["f1_at_5px"], center["pck_at_5px"], combined["pck_at_2px"],
                -combined["prediction_count"], item["center_threshold"], item["vertex_threshold"])
    best = max(candidates, key=key)
    result = {
        "status": "COMPLETED",
        "grid": list(values),
        "frames": len(rows),
        "selection_rule": "max combined F1_5, then center PCK5, combined PCK2, fewer predictions, higher thresholds",
        "best": {k: v for k, v in best.items() if k != "per_frame"},
        "candidates": [{k: v for k, v in item.items() if k != "per_frame"} for item in candidates],
        "best_rows": best["per_frame"],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps({"status": result["status"], "best": result["best"], "frames": len(rows)}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
