"""Build C0, E_loc_neck_mild_v1 and exploratory E_det from bundled donors."""
from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment


KINDS = ("center", "vertex")


def visible(scene: dict, kind: str) -> np.ndarray:
    if kind == "vertex":
        points, mask = scene["corners_xy"], scene["visible_corners"]
    else:
        points, mask = scene["centers_xy"], scene["visible_centers"]
    return np.asarray([point for point, keep in zip(points, mask) if keep], float).reshape(-1, 2)


def normalize(points: np.ndarray, low: np.ndarray, high: np.ndarray) -> np.ndarray:
    return (points - low) / np.maximum(high - low, 1e-6)


def chamfer(left: np.ndarray, right: np.ndarray) -> float:
    if not len(left) or not len(right):
        return 2.0
    distance = np.linalg.norm(left[:, None] - right[None, :], axis=2)
    return float(distance.min(axis=1).mean() + distance.min(axis=0).mean())


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--annotations", type=Path, required=True)
    parser.add_argument("--split", type=Path, required=True)
    parser.add_argument("--hidden-gt", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error(f"output must be new: {args.output}")
    args.output.mkdir(parents=True)
    split_payload = json.loads(args.split.read_text(encoding="utf-8"))
    split = {row["frame_id"]: row["observation_prior_split"] for row in split_payload["frames"]}
    grouped = defaultdict(lambda: {"center": [], "vertex": [], "extra": []})
    for line in args.annotations.read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        if row["entity"] != "prediction" or split[row["frame_id"]] != "calibration":
            continue
        key = (row["frame_id"], row["gt_box_id"], row["predicted_box_id"])
        if row.get("matched_at_20px") and not row.get("annotation_ambiguous"):
            residual = np.asarray(row["residual_full_px"], float)
            side = np.asarray([row["crop_side_x"], row["crop_side_y"]], float)
            gt_norm = np.asarray(row["xy_roi_norm"], float) - residual / side
            grouped[key][row["kind"]].append({
                "gt_norm": gt_norm.tolist(), "residual_full_px": residual.tolist(),
                "confidence": row["confidence"], "source_point_id": row["point_id"],
                "side": side.tolist(),
            })
        elif row["label"] == "EXTRA_PREDICTION_OVER_20PX":
            grouped[key]["extra"].append({"kind": row["kind"], "xy_roi_norm": row["xy_roi_norm"],
                                           "confidence": row["confidence"], "source_point_id": row["point_id"]})
    donors = []
    for key, data in grouped.items():
        all_points = [item for kind in KINDS for item in data[kind]]
        if not all_points:
            continue
        points = np.asarray([item["gt_norm"] for item in all_points], float)
        low, high = points.min(axis=0), points.max(axis=0)
        side = np.median(np.asarray([item["side"] for item in all_points], float), axis=0)
        donors.append({"key": key, "points": data, "layout_low": low, "layout_high": high,
                       "roi_side": side})
    pool_by_kind = {kind: [(donor, item) for donor in donors for item in donor["points"][kind]]
                    for kind in KINDS}
    hidden_rows = [json.loads(line) for line in args.hidden_gt.read_text(encoding="utf-8").splitlines() if line.strip()]

    files = {name: (args.output / name).open("w", encoding="utf-8") for name in
             ("c0_observations.jsonl", "eloc_observations.jsonl", "edet_observations.jsonl",
              "hidden_gt.jsonl", "migration_rows.jsonl")}
    supplements = 0
    layout_errors, scale_ratios, donor_counts = [], [], []
    try:
        for scene_index, hidden in enumerate(hidden_rows):
            scene = hidden["scene"]
            target = {kind: visible(scene, kind) for kind in KINDS}
            all_target = np.vstack([target[kind] for kind in KINDS])
            target_low, target_high = all_target.min(axis=0), all_target.max(axis=0)
            target_norm = {kind: normalize(target[kind], target_low, target_high) for kind in KINDS}
            ranked = []
            for donor in donors:
                dl, dh = donor["layout_low"], donor["layout_high"]
                cost = 0.0
                for kind in KINDS:
                    dp = np.asarray([item["gt_norm"] for item in donor["points"][kind]], float).reshape(-1, 2)
                    dn = normalize(dp, dl, dh) if len(dp) else dp
                    cost += chamfer(target_norm[kind], dn)
                    cost += 0.03 * abs(len(target[kind]) - len(dp))
                ranked.append((cost, donor))
            ranked.sort(key=lambda item: (item[0], item[1]["key"]))
            # Deterministic selection among the best eight prevents the bank from
            # collapsing onto only the few complete, easiest donors.
            donor_cost, donor = ranked[(scene_index * 17 + 3) % min(8, len(ranked))]
            donor_counts.append({kind: len(donor["points"][kind]) for kind in KINDS})
            layout_errors.append(donor_cost)
            donor_span = np.maximum(donor["layout_high"] - donor["layout_low"], 0.05)
            target_span = np.maximum(target_high - target_low, 8.0)
            roi_size = target_span / donor_span
            roi_low = target_low - donor["layout_low"] * roi_size
            roi_high = roi_low + roi_size
            image_size = np.asarray([scene["width"], scene["height"]], float)
            roi_low = np.maximum(0.0, roi_low)
            roi_high = np.minimum(image_size, roi_high)
            roi_size = np.maximum(roi_high - roi_low, 8.0)
            scale_ratios.append(float(math.sqrt(np.prod(roi_size) / np.prod(donor["roi_side"]))))

            eloc_points = {kind: [] for kind in KINDS}
            migration = {"frame_key": hidden["frame_key"], "scene_index": scene_index,
                         "donor": [str(x) for x in donor["key"]], "layout_cost": donor_cost,
                         "roi_low": roi_low.tolist(), "roi_high": roi_high.tolist(),
                         "supplements": [], "assignments": []}
            for kind in KINDS:
                dp = np.asarray([item["gt_norm"] for item in donor["points"][kind]], float).reshape(-1, 2)
                dn = normalize(dp, donor["layout_low"], donor["layout_high"]) if len(dp) else dp
                tn = target_norm[kind]
                pairs = []
                if len(tn) and len(dn):
                    rows, cols = linear_sum_assignment(np.linalg.norm(tn[:, None] - dn[None, :], axis=2))
                    pairs = list(zip(rows.tolist(), cols.tolist()))
                assigned = {}
                for ti, di in pairs:
                    assigned[ti] = donor["points"][kind][di]
                for ti, gt_xy in enumerate(target[kind]):
                    source = assigned.get(ti)
                    if source is None:
                        candidates = pool_by_kind[kind]
                        _, source = min(candidates, key=lambda pair: np.linalg.norm(
                            target_norm[kind][ti] - normalize(np.asarray(pair[1]["gt_norm"])[None],
                                                              pair[0]["layout_low"], pair[0]["layout_high"])[0]))
                        supplements += 1
                        migration["supplements"].append({"kind": kind, "target_index": ti})
                    residual = np.asarray(source["residual_full_px"], float)
                    xy = gt_xy + residual
                    roi_norm = (xy - roi_low) / roi_size
                    eloc_points[kind].append({"kind": kind, "xy_full": xy.tolist(),
                                               "xy_roi_norm": roi_norm.tolist(),
                                               "xy_detector_bbox_norm": roi_norm.tolist(),
                                               "confidence": source["confidence"],
                                               "crop_side_x": float(roi_size[0]),
                                               "crop_side_y": float(roi_size[1])})
                    migration["assignments"].append({"kind": kind, "target_index": ti,
                                                       "source_point_id": source["source_point_id"]})

            c0 = {"frame_key": hidden["frame_key"], "K": scene["K"],
                  "image_size": [scene["width"], scene["height"]],
                  "vertices_xy": target["vertex"].tolist(), "centers_xy": target["center"].tolist(),
                  "vertex_observations": [{"kind": "vertex", "xy_full": xy.tolist(), "confidence": 0.95,
                                            "xy_roi_norm": ((xy - roi_low) / roi_size).tolist(),
                                            "xy_detector_bbox_norm": ((xy - roi_low) / roi_size).tolist(),
                                            "crop_side_x": float(roi_size[0]), "crop_side_y": float(roi_size[1])}
                                           for xy in target["vertex"]],
                  "center_observations": [{"kind": "center", "xy_full": xy.tolist(), "confidence": 0.95,
                                            "xy_roi_norm": ((xy - roi_low) / roi_size).tolist(),
                                            "xy_detector_bbox_norm": ((xy - roi_low) / roi_size).tolist(),
                                            "crop_side_x": float(roi_size[0]), "crop_side_y": float(roi_size[1])}
                                           for xy in target["center"]],
                  "observed_roi_xyxy": [*roi_low.tolist(), *roi_high.tolist()], "timestamp_s": None}
            eloc = {**c0, "vertices_xy": [p["xy_full"] for p in eloc_points["vertex"]],
                    "centers_xy": [p["xy_full"] for p in eloc_points["center"]],
                    "vertex_observations": eloc_points["vertex"],
                    "center_observations": eloc_points["center"]}
            edet_points = {}
            for kind in KINDS:
                keep = min(len(target[kind]), len(donor["points"][kind]))
                edet_points[kind] = eloc_points[kind][:keep]
            for extra in donor["points"]["extra"]:
                xy = roi_low + np.asarray(extra["xy_roi_norm"], float) * roi_size
                edet_points[extra["kind"]].append({"kind": extra["kind"], "xy_full": xy.tolist(),
                    "xy_roi_norm": extra["xy_roi_norm"], "xy_detector_bbox_norm": extra["xy_roi_norm"],
                    "confidence": extra["confidence"], "crop_side_x": float(roi_size[0]),
                    "crop_side_y": float(roi_size[1])})
            edet = {**c0, "vertices_xy": [p["xy_full"] for p in edet_points["vertex"]],
                    "centers_xy": [p["xy_full"] for p in edet_points["center"]],
                    "vertex_observations": edet_points["vertex"], "center_observations": edet_points["center"]}
            for name, row in (("c0_observations.jsonl", c0), ("eloc_observations.jsonl", eloc),
                              ("edet_observations.jsonl", edet), ("hidden_gt.jsonl", hidden),
                              ("migration_rows.jsonl", migration)):
                files[name].write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
    finally:
        for stream in files.values():
            stream.close()
    report = {"status": "COMPLETE", "scenes": len(hidden_rows), "donor_instances": len(donors),
              "donor_split": "calibration_only", "migration": "APPROXIMATE_LAYOUT_SCALE_MATCHED",
              "supplemented_target_points": supplements,
              "layout_cost": {"p50": float(np.percentile(layout_errors, 50)),
                              "p95": float(np.percentile(layout_errors, 95)),
                              "max": float(np.max(layout_errors))},
              "target_over_donor_roi_scale": {"p50": float(np.percentile(scale_ratios, 50)),
                                               "p95": float(np.percentile(scale_ratios, 95))},
              "donor_count_ranges": {kind: [min(x[kind] for x in donor_counts),
                                             max(x[kind] for x in donor_counts)] for kind in KINDS},
              "solver_observation_fields": ["xy_full", "confidence", "xy_roi_norm", "crop_side_x", "crop_side_y"],
              "gt_isolation": "donor IDs and scene GT are absent from solver observations except generated xy/K/ROI"}
    (args.output / "migration_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
