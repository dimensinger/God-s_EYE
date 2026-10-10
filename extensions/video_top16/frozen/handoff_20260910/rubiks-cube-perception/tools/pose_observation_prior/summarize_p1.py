"""Create P1 split provenance and complete residual/error summaries."""
from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

VAL_GROUPS = {"597500423", "469175086", "116904748385642", "116910939183959",
              "116911224392468", "116913153837691"}
HOLDOUT_GROUPS = {"811931715", "116885387479018", "116904278628923"}


def quantiles(values: list[float]) -> dict | None:
    if not values:
        return None
    array = np.asarray(values, float)
    return {"n": len(values), "mean": float(array.mean()), "p50": float(np.percentile(array, 50)),
            "p90": float(np.percentile(array, 90)), "p95": float(np.percentile(array, 95)),
            "p99": float(np.percentile(array, 99)), "max": float(array.max())}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--raw", type=Path, required=True)
    parser.add_argument("--annotations", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    frames = [json.loads(line) for line in args.manifest.read_text(encoding="utf-8").splitlines() if line.strip()]
    split_rows = []
    for row in frames:
        video_id = row.get("video_id")
        if video_id is None:
            split, role = "unresolved", "EXCLUDED_FROM_FIT_VIDEO_UNKNOWN"
        elif video_id in HOLDOUT_GROUPS:
            split, role = "confirmation", "RESERVED_EXPOSED_CONFIRMATION"
        elif video_id in VAL_GROUPS:
            split, role = "development", "IN_SAMPLE_EXPLORATORY_DEVELOPMENT"
        else:
            split, role = "calibration", "IN_SAMPLE_EXPLORATORY_CALIBRATION"
        split_rows.append({**row, "observation_prior_split": split, "split_role": role})
    by_frame = {row["frame_id"]: row for row in split_rows}
    split_manifest = {
        "status": "IN_SAMPLE_EXPLORATORY",
        "reason": "the current checkpoint trained on real_train and was selected on real_val; the later video split does not make it independent",
        "confirmation_is_formal": False,
        "counts": dict(Counter(row["observation_prior_split"] for row in split_rows)),
        "video_counts": {split: len({row["video_id"] for row in split_rows
                                     if row["observation_prior_split"] == split and row["video_id"]})
                         for split in ("calibration", "development", "confirmation", "unresolved")},
        "frames": split_rows,
    }
    (args.output / "split_manifest.json").write_text(
        json.dumps(split_manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    raw_rows = [json.loads(line) for line in args.raw.read_text(encoding="utf-8").splitlines() if line.strip()]
    frame_point_count = {row["frame_id"]: len(row["points"]) for row in raw_rows}
    frame_status = Counter((by_frame[row["frame_id"]]["observation_prior_split"], row["status"])
                           for row in raw_rows)
    buckets = defaultdict(lambda: {"distance": [], "residual_x_full": [], "residual_y_full": [],
                                   "residual_norm_roi320": [], "confidence": [], "frames": set(),
                                   "videos": set(), "point_counts": []})
    label_counts = Counter()
    for line in args.annotations.read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        split = by_frame[row["frame_id"]]["observation_prior_split"]
        label_counts[(split, row["entity"], row["label"])] += 1
        if row["entity"] != "prediction" or not row.get("matched_at_20px") or row.get("annotation_ambiguous"):
            continue
        for key in ((split, row["kind"]), ("all", row["kind"])):
            bucket = buckets[key]
            bucket["distance"].append(row["distance_px"])
            bucket["residual_x_full"].append(row["residual_full_px"][0])
            bucket["residual_y_full"].append(row["residual_full_px"][1])
            bucket["residual_norm_roi320"].append(float(np.linalg.norm(row["residual_roi320_px"])))
            bucket["confidence"].append(row["confidence"])
            bucket["frames"].add(row["frame_id"])
            if row.get("video_id"):
                bucket["videos"].add(row["video_id"])
            bucket["point_counts"].append(frame_point_count[row["frame_id"]])
    report = {
        "scope": "all 3059 frames; raw failure frames remain in denominators",
        "matching_residual_gate_px": 20,
        "frame_status": [{"split": key[0], "status": key[1], "count": value}
                         for key, value in sorted(frame_status.items())],
        "label_counts": [{"split": key[0], "entity": key[1], "label": key[2], "count": value}
                         for key, value in sorted(label_counts.items())],
        "matched_nonambiguous": {},
    }
    for key, bucket in sorted(buckets.items()):
        report["matched_nonambiguous"]["/".join(key)] = {
            "frames": len(bucket["frames"]), "videos": len(bucket["videos"]),
            "distance_full_px": quantiles(bucket["distance"]),
            "residual_x_full_px": quantiles(bucket["residual_x_full"]),
            "residual_y_full_px": quantiles(bucket["residual_y_full"]),
            "residual_norm_roi320_px": quantiles(bucket["residual_norm_roi320"]),
            "confidence": quantiles(bucket["confidence"]),
            "frame_prediction_count": quantiles(bucket["point_counts"]),
        }
    (args.output / "error_distribution.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"split_counts": split_manifest["counts"], "matched_buckets": len(buckets)}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
