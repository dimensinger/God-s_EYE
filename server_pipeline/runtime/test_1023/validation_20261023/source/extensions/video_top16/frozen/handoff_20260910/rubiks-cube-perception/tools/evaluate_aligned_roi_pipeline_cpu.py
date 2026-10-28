#!/usr/bin/env python3
"""Measure aligned n accuracy with GT crops versus predicted locator crops."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from tools.benchmark_aligned_roi_pipeline_cpu import (
    compile_graph, decode, direct_square_tensor, invoke, letterbox, restore_boxes,
)
from tools.evaluate_cube_cascade import ImageReader, deduplicate_points, match_points, percentiles
from tools.prepare_aligned_roi_dataset import crop_resize, square_bounds
from core.perception.yolo_detector_cpu import numpy_classwise_nms


KINDS = ("center", "vertex")


def invoke_all(request, tensor):
    request.infer({0: tensor}, share_inputs=True)
    return [request.get_output_tensor(i).data.copy() for i in range(3)]


def predict_boxes(frame, request, confidence=0.25, nms_iou=0.7, locator_size=320, locator_format="yolo"):
    tensor, transform = letterbox(frame, (locator_size, locator_size))
    if locator_format == "yolo":
        raw = invoke(request, tensor)
        boxes, classes, scores = decode(raw, confidence, nms_iou)
        selected = classes == 0; boxes, scores = boxes[selected], scores[selected]
    else:
        heat, offset, size = invoke_all(request, tensor)
        probability = 1 / (1 + np.exp(-np.clip(heat[0, 0], -30, 30)))
        peaks = (probability == cv2.dilate(probability, np.ones((3, 3), np.uint8))) & (probability >= confidence)
        ys, xs = np.where(peaks); scores = probability[ys, xs]
        order = np.argsort(-scores, kind="stable")[:32]; ys, xs, scores = ys[order], xs[order], scores[order]
        sigmoid = lambda x: 1 / (1 + np.exp(-np.clip(x, -30, 30)))
        softplus = lambda x: np.log1p(np.exp(-np.abs(x))) + np.maximum(x, 0)
        cx = (xs + sigmoid(offset[0, 0, ys, xs])) * (locator_size / heat.shape[-1])
        cy = (ys + sigmoid(offset[0, 1, ys, xs])) * (locator_size / heat.shape[-2])
        ww = softplus(size[0, 0, ys, xs]) * locator_size; hh = softplus(size[0, 1, ys, xs]) * locator_size
        boxes = np.column_stack((cx - ww / 2, cy - hh / 2, cx + ww / 2, cy + hh / 2))
        kept, _ = numpy_classwise_nms(boxes, scores, np.zeros(len(scores), np.int64), iou_threshold=nms_iou, max_det=32)
        boxes, scores = boxes[kept], scores[kept]
    boxes = restore_boxes(boxes, transform, frame.shape[:2])
    order = np.argsort(-scores, kind="stable")[:16]
    return boxes[order]


def predict_points(frame, boxes, request):
    points = []
    for crop_id, box in enumerate(boxes):
        low, high = square_bounds(box, 1.2)
        crop = crop_resize(frame, low, high, 384)
        raw = invoke(request, direct_square_tensor(crop))
        point_boxes, classes, scores = decode(raw, 0.25)
        side = float(high[0] - low[0])
        centers = (point_boxes[:, :2] + point_boxes[:, 2:]) * 0.5
        centers = np.asarray(low, dtype=np.float64) + centers * (side / 384.0)
        for xy, class_id, score in zip(centers, classes, scores):
            if class_id in (1, 2):
                points.append({"kind": "center" if class_id == 1 else "vertex",
                               "xy_full": xy.tolist(), "confidence": float(score),
                               "crop_id": crop_id})
    return deduplicate_points(points, 2.0)


def score(record, points):
    return {kind: match_points(
        [p["xy_original_px"] for p in record.get("points", []) if p["kind"] == kind],
        [p["xy_full"] for p in points if p["kind"] == kind],
    ) for kind in KINDS}


def aggregate(items):
    def one(metrics):
        keys = ("ground_truth_count", "prediction_count", "matched_count",
                "false_negative_count", "false_positive_count", "correct_at_2px", "correct_at_5px")
        out = {key: sum(m[key] for m in metrics) for key in keys}
        gt, pred = out["ground_truth_count"], out["prediction_count"]
        out["recall_at_20px"] = out["matched_count"] / gt if gt else None
        out["precision_at_20px"] = out["matched_count"] / pred if pred else None
        for threshold in (2, 5):
            correct = out[f"correct_at_{threshold}px"]
            out[f"pck_at_{threshold}px"] = correct / gt if gt else None
            out[f"precision_at_{threshold}px"] = correct / pred if pred else None
        correct = out["correct_at_5px"]
        out["f1_at_5px"] = 2 * correct / (gt + pred) if gt + pred else None
        return out
    by_kind = {kind: one([row[kind] for row in items]) for kind in KINDS}
    by_kind["combined"] = one([row[kind] for row in items for kind in KINDS])
    return by_kind


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--locator-xml", type=Path, required=True)
    p.add_argument("--points-xml", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--threads", type=int, choices=(1, 2, 4), default=4)
    p.add_argument("--warmup", type=int, default=10)
    p.add_argument("--locator-confidence", type=float, default=0.25)
    p.add_argument("--locator-nms-iou", type=float, default=0.7)
    p.add_argument("--locator-size", type=int, default=320)
    p.add_argument("--locator-format", choices=("yolo", "l192"), default="yolo")
    args = p.parse_args()
    if args.output.exists():
        p.error("output must be new")
    records = [json.loads(line) for line in args.manifest.read_text(encoding="utf-8").splitlines() if line.strip()]
    records = [record for record in records if record.get("split") == "development"]
    import openvino as ov
    cv2.setNumThreads(1)
    core = ov.Core()
    _, locator_request = compile_graph(core, args.locator_xml, args.threads)
    _, point_request = compile_graph(core, args.points_xml, args.threads)
    for _ in range(args.warmup):
        invoke(locator_request, np.zeros((1, 3, args.locator_size, args.locator_size), np.float32))
        invoke(point_request, np.zeros((1, 3, 384, 384), np.float32))
    reader = ImageReader(args.manifest.parent)
    rows = []
    timing = []
    try:
        for index, record in enumerate(records):
            frame = reader.read(record)
            start = time.perf_counter()
            predicted_boxes = predict_boxes(frame, locator_request, args.locator_confidence, args.locator_nms_iou, args.locator_size, args.locator_format)
            located = time.perf_counter()
            predicted_points = predict_points(frame, predicted_boxes, point_request)
            predicted_done = time.perf_counter()
            gt_boxes = [item["bbox_xyxy"] for item in record.get("cube_instances", [])
                        if item.get("bbox_xyxy") is not None]
            gt_points = predict_points(frame, gt_boxes, point_request)
            gt_done = time.perf_counter()
            rows.append({"sample_id": record["sample_id"],
                         "predicted_roi": score(record, predicted_points),
                         "gt_roi": score(record, gt_points),
                         "predicted_roi_count": len(predicted_boxes), "gt_roi_count": len(gt_boxes),
                         "predicted_point_count": len(predicted_points), "gt_roi_point_count": len(gt_points)})
            timing.append({"locator": (located - start) * 1000,
                           "predicted_pipeline": (predicted_done - start) * 1000,
                           "gt_roi_points": (gt_done - predicted_done) * 1000})
            if (index + 1) % 50 == 0:
                print(json.dumps({"processed": index + 1, "total": len(records)}), flush=True)
    finally:
        reader.close()
    predicted = aggregate([row["predicted_roi"] for row in rows])
    gt_roi = aggregate([row["gt_roi"] for row in rows])
    result = {"status": "COMPLETED", "frames": len(rows), "device": "CPU",
              "threads": args.threads, "confidence": 0.25,
              "locator_confidence": args.locator_confidence, "locator_nms_iou": args.locator_nms_iou,
              "locator_size": args.locator_size,
              "locator_format": args.locator_format,
              "crop_scale": 1.2,
              "predicted_roi": predicted, "gt_roi": gt_roi,
              "delta_predicted_minus_gt_roi_pp": {
                  key: 100 * (predicted["combined"][key] - gt_roi["combined"][key])
                  for key in ("pck_at_2px", "pck_at_5px", "precision_at_5px", "f1_at_5px")},
              "roi_counts": {"predicted": percentiles([row["predicted_roi_count"] for row in rows]),
                             "gt": percentiles([row["gt_roi_count"] for row in rows])},
              "timing_ms": {key: percentiles([row[key] for row in timing]) for key in timing[0]},
              "scope": "real412 development images; no segmentation; GT used only for scoring and GT-crop control"}
    args.output.mkdir(parents=True)
    (args.output / "frames.jsonl").write_text(
        "".join(json.dumps(row, allow_nan=False) + "\n" for row in rows), encoding="utf-8")
    (args.output / "summary.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
