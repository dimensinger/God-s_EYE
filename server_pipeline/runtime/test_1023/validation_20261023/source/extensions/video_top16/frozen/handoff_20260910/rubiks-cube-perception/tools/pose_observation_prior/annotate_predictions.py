"""Associate frozen raw predictions with GT in a separate offline process."""
from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np

try:
    from .matching import gated_assignment, pairwise_distances
except ImportError:
    from matching import gated_assignment, pairwise_distances


KINDS = ("center", "vertex")
THRESHOLDS = (2.0, 5.0, 20.0)


def parse_labels(image_path: Path, width: int, height: int) -> tuple[list[dict], list[dict]]:
    label = Path(str(image_path).replace("/images/", "/labels/")).with_suffix(".txt")
    boxes, points = [], []
    for line_index, line in enumerate(label.read_text(encoding="utf-8").splitlines()):
        if not line.strip():
            continue
        cls, x, y, w, h = map(float, line.split()[:5])
        cls = int(cls)
        x, y, w, h = x * width, y * height, w * width, h * height
        if cls == 0:
            boxes.append({"gt_box_id": len(boxes), "xyxy": [x - w / 2, y - h / 2, x + w / 2, y + h / 2],
                          "label_line": line_index})
        elif cls in (1, 2):
            points.append({"gt_point_id": len(points), "kind": "center" if cls == 1 else "vertex",
                           "xy_full": [x, y], "label_line": line_index})
    return boxes, points


def box_iou(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    if not len(left) or not len(right):
        return np.empty((len(left), len(right)))
    low = np.maximum(left[:, None, :2], right[None, :, :2])
    high = np.minimum(left[:, None, 2:], right[None, :, 2:])
    inter = np.prod(np.maximum(0.0, high - low), axis=2)
    la = np.prod(np.maximum(0.0, left[:, 2:] - left[:, :2]), axis=1)
    ra = np.prod(np.maximum(0.0, right[:, 2:] - right[:, :2]), axis=1)
    return inter / np.maximum(la[:, None] + ra[None, :] - inter, 1e-12)


def assign_gt_points(points: list[dict], boxes: list[dict]) -> tuple[dict[int, list[dict]], list[dict]]:
    grouped = defaultdict(list)
    ambiguous = []
    if not boxes:
        return grouped, [dict(point, reason="NO_GT_BOX") for point in points]
    b = np.asarray([box["xyxy"] for box in boxes], float)
    centres = (b[:, :2] + b[:, 2:]) / 2
    sizes = np.maximum(b[:, 2:] - b[:, :2], 1.0)
    for point in points:
        xy = np.asarray(point["xy_full"])
        inside = np.where(np.all((xy >= b[:, :2]) & (xy <= b[:, 2:]), axis=1))[0]
        if len(inside) != 1:
            ambiguous.append(dict(point, reason="GT_POINT_BOX_AMBIGUOUS", candidate_gt_boxes=inside.tolist()))
            continue
        grouped[int(inside[0])].append(point)
    return grouped, ambiguous


def annotate_frame(row: dict) -> tuple[list[dict], list[dict], dict]:
    h, w = row["image_hw"]
    gt_boxes, gt_points = parse_labels(Path(row["source"]), w, h)
    grouped_gt, ambiguous_gt = assign_gt_points(gt_points, gt_boxes)
    pred_boxes = np.asarray([item["xyxy"] for item in row["detections"]], float).reshape(-1, 4)
    gt_box_array = np.asarray([item["xyxy"] for item in gt_boxes], float).reshape(-1, 4)
    iou = box_iou(gt_box_array, pred_boxes)
    box_pairs = gated_assignment(1.0 - iou, iou >= 0.10) if iou.size else []
    pred_to_gt = {pred: gt for gt, pred in box_pairs}
    annotations = []
    unassigned = [
        {"entity": "ground_truth", "frame_id": row["frame_id"], "source": row["source"], **item}
        for item in ambiguous_gt
    ]
    for point in row["points"]:
        pred_box = int(point["detection_id"])
        if pred_box not in pred_to_gt:
            unassigned.append({"entity": "prediction", "frame_id": row["frame_id"],
                               "point_id": point["point_id"], "reason": "UNMATCHED_PREDICTED_BOX"})

    matched_gt_ids = set()
    matched_pred_ids = set()
    threshold_counts = {str(int(t)): 0 for t in THRESHOLDS}
    for pred_box, gt_box in pred_to_gt.items():
        for kind in KINDS:
            gt = [item for item in grouped_gt[gt_box] if item["kind"] == kind]
            pred = [item for item in row["points"] if item["detection_id"] == pred_box and item["kind"] == kind]
            distance = pairwise_distances([x["xy_full"] for x in gt], [x["xy_full"] for x in pred])
            matches = {}
            for threshold in THRESHOLDS:
                pairs = gated_assignment(distance, distance <= threshold) if distance.size else []
                matches[threshold] = pairs
                threshold_counts[str(int(threshold))] += len(pairs)
            match20_by_pred = {j: (i, float(distance[i, j])) for i, j in matches[20.0]}
            match5_pred = {j for _, j in matches[5.0]}
            match2_pred = {j for _, j in matches[2.0]}
            duplicate_gt = set()
            if len(gt) > 1:
                gd = pairwise_distances([x["xy_full"] for x in gt], [x["xy_full"] for x in gt])
                duplicate_gt = {i for i in range(len(gt)) if np.any((gd[i] <= 2.0) & (gd[i] > 0))}
            for j, item in enumerate(pred):
                base = {"entity": "prediction", "frame_id": row["frame_id"], "source": row["source"],
                        "video_id": row.get("video_id"), "train_exposure": row["train_exposure"],
                        "point_id": item["point_id"], "kind": kind, "xy_full": item["xy_full"],
                        "xy_roi_norm": item["xy_roi_norm"],
                        "xy_detector_bbox_norm": item["xy_detector_bbox_norm"],
                        "confidence": item["confidence"], "crop_id": item["crop_id"],
                        "crop_side_x": item["crop_side_x"], "crop_side_y": item["crop_side_y"],
                        "gt_box_id": gt_box, "predicted_box_id": pred_box,
                        "matched_at_2px": j in match2_pred, "matched_at_5px": j in match5_pred,
                        "matched_at_20px": j in match20_by_pred, "annotation_ambiguous": False}
                if j in match20_by_pred:
                    i, d = match20_by_pred[j]
                    residual = (np.asarray(item["xy_full"]) - np.asarray(gt[i]["xy_full"])).tolist()
                    base.update({"gt_point_id": gt[i]["gt_point_id"], "distance_px": d,
                                 "residual_full_px": residual,
                                 "residual_roi320_px": [residual[0] * 320.0 / item["crop_side_x"],
                                                        residual[1] * 320.0 / item["crop_side_y"]],
                                 "annotation_ambiguous": i in duplicate_gt,
                                 "label": "MATCH_5PX" if j in match5_pred else "LOCALIZATION_5_TO_20PX"})
                    matched_gt_ids.add(gt[i]["gt_point_id"])
                    matched_pred_ids.add(item["point_id"])
                else:
                    base.update({"gt_point_id": None, "distance_px": None, "residual_full_px": None,
                                 "residual_roi320_px": None, "label": "EXTRA_PREDICTION_OVER_20PX"})
                annotations.append(base)

    for gt in gt_points:
        if gt["gt_point_id"] not in matched_gt_ids:
            annotations.append({"entity": "ground_truth", "frame_id": row["frame_id"], "source": row["source"],
                                "video_id": row.get("video_id"), "train_exposure": row["train_exposure"],
                                "gt_point_id": gt["gt_point_id"], "kind": gt["kind"], "xy_full": gt["xy_full"],
                                "label": "UNMATCHED_ANNOTATED_GT"})
    audit = {"frame_id": row["frame_id"], "gt_boxes": len(gt_boxes), "predicted_boxes": len(pred_boxes),
             "associated_boxes": len(box_pairs), "gt_points": len(gt_points), "predicted_points": len(row["points"]),
             "matches": threshold_counts, "unassigned": len(unassigned)}
    return annotations, unassigned, audit


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error(f"output must be new: {args.output}")
    args.output.mkdir(parents=True)
    all_annotations, all_unassigned, audits = [], [], []
    for line in args.raw.read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        if row["status"] != "OK":
            audits.append({"frame_id": row["frame_id"], "status": row["status"], "gt_boxes": None,
                           "predicted_boxes": 0, "associated_boxes": 0, "gt_points": None,
                           "predicted_points": 0, "matches": {"2": 0, "5": 0, "20": 0}, "unassigned": 0})
            continue
        annotations, unassigned, audit = annotate_frame(row)
        all_annotations.extend(annotations)
        all_unassigned.extend(unassigned)
        audits.append(audit)
    (args.output / "point_annotations.jsonl").write_text(
        "".join(json.dumps(x, ensure_ascii=False, allow_nan=False) + "\n" for x in all_annotations), encoding="utf-8")
    (args.output / "unassigned_cases.json").write_text(
        json.dumps(all_unassigned, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    totals = Counter()
    for row in audits:
        for key in ("predicted_boxes", "associated_boxes", "predicted_points", "unassigned"):
            totals[key] += row.get(key) or 0
        for threshold, count in row["matches"].items():
            totals[f"matches_{threshold}px"] += count
    report = {"schema": "pose-observation-prior-annotation-v1", "frames": len(audits),
              "annotation_rows": len(all_annotations), "unassigned_cases": len(all_unassigned),
              "totals": dict(totals), "matching": "maximum-cardinality-then-minimum-distance",
              "box_gate_iou": 0.10, "point_gates_full_image_px": list(THRESHOLDS)}
    (args.output / "matching_audit.json").write_text(
        json.dumps({**report, "per_frame": audits}, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
