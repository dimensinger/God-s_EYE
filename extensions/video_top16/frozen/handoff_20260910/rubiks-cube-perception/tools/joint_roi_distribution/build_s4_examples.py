"""Build one traceable S4 input/output example from an existing S1 instance."""
from __future__ import print_function

import argparse
import json
from pathlib import Path

from build_s3_tables import make_point_rows

ROOT = Path(__file__).resolve().parents[2]
TARGET_INSTANCE = "dc76fa74a0157ecf4abd1b2d:g0:p0"


def read_target(path, target_id):
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            if row["instance_id"] == target_id:
                return row
    raise RuntimeError("target instance not found")


def train_target(label):
    if label in ("MATCH_5PX", "LOCALIZATION_5_TO_20PX"):
        return 1
    if label == "EXTRA_RELIABLE":
        return 0
    return None
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--run-id", default="20260921_run001")
    args = parser.parse_args()
    root = args.root.resolve()
    run = root / "artifacts/joint_roi_distribution_v1" / args.run_id
    instance = read_target(run / "s1/instances.jsonl", TARGET_INSTANCE)
    features = {
        row["frame_id"] + ":" + str(i): row
        for i, row in enumerate(make_point_rows(instance))
    }
    points = []
    feature_rows = make_point_rows(instance)
    for point, feat in zip(instance["predicted_points"], feature_rows):
        u, v = point["xy_roi_norm_recomputed"]
        item = {
            "bookkeeping_point_id_not_model_input": point["point_id"],
            "T0": {"kind": point["kind"], "confidence": point["confidence"]},
            "T1": {
                "kind": point["kind"], "confidence": point["confidence"],
                "u": u, "v": v,
            },
            "T2_simple_additions": {
                "nearest_same_norm": feat["nearest_same_norm"],
                "nearest_other_norm": feat["nearest_other_norm"],
                "same_neighbors_r025": feat["same_neighbors_r025"],
                "other_neighbors_r025": feat["other_neighbors_r025"],
                "rel_other_centroid_dx": feat["rel_other_centroid_dx"],
                "rel_other_centroid_dy": feat["rel_other_centroid_dy"],
                "rel_other_centroid_distance": feat["rel_other_centroid_distance"],
                "same_class_missing": feat["nearest_same_norm"] is None,
                "other_class_missing": feat["nearest_other_norm"] is None,
            },
            "offline_target_not_model_input": {
                "label_name": point["offline_label"],
                "train_target": train_target(point["offline_label"]),
            },
        }
        points.append(item)
    doc = {
        "schema": "joint-roi-distribution-s4-example-v1",
        "task": "per-predicted-point credibility",
        "input_order": "unordered; permutation must not change restored per-point outputs",
        "example_instance": {
            "frame_id": instance["frame_id"],
            "instance_id": instance["instance_id"],
            "split": instance["observation_prior_split"],
            "video_id": instance["video_id"],
            "roi_xyxy": instance["roi"]["xyxy"],
            "predicted_point_count": len(points),
            "points": points,
        },
        "notes": [
            "GT coordinates, GT distance, match IDs, frame_id and video_id are audit fields only and are never model inputs.",
            "T2 set-network form receives the unordered collection of T1 point fields and no fixed physical vertex numbering.",
            "train_target null means excluded from positive/negative training.",
        ],
    }
    out = run / "s4/input_output_examples.json"
    out.write_text(json.dumps(doc, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(str(out))
    return 0


if __name__ == "__main__":
    main()
