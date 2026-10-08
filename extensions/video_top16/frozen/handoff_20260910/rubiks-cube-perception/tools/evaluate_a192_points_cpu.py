#!/usr/bin/env python3
"""Cache L256 -> ROI -> A192 and n384 point predictions on real images.

This runner deliberately separates network execution from threshold search.  For
each frame it stores A192 heatmap/offset outputs for every predicted ROI, so a
later calibration pass can decode several thresholds without running a model
again.  It does not evaluate pose or facelet IoU.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from tools.benchmark_aligned_roi_pipeline_cpu import (
    compile_graph,
    decode as decode_yolo,
    direct_square_tensor,
    invoke,
    letterbox,
    restore_boxes,
)
from tools.evaluate_aligned_roi_pipeline_cpu import predict_points as predict_n384_points
from tools.evaluate_cube_cascade import ImageReader, deduplicate_points, match_points, percentiles
from tools.prepare_aligned_roi_dataset import crop_resize, square_bounds


KINDS = ("center", "vertex")


def sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30.0, 30.0)))


def invoke_outputs(request, tensor: np.ndarray) -> list[np.ndarray]:
    request.infer({0: tensor}, share_inputs=True)
    return [request.get_output_tensor(i).data.copy() for i in range(len(request.model_outputs))]


def decode_a192(heat_logits: np.ndarray, offset_logits: np.ndarray,
                threshold: float, topk: int = 32) -> list[dict]:
    """Decode one A192 output into normalized point records."""
    if heat_logits.shape != (2, 96, 96) or offset_logits.shape != (4, 96, 96):
        raise ValueError(f"unexpected A192 output shapes: {heat_logits.shape}, {offset_logits.shape}")
    probabilities = sigmoid(heat_logits)
    result: list[dict] = []
    for class_id, kind in enumerate(KINDS):
        # OpenCV's dilation gives the same 3x3 local-max semantics as the
        # training decoder. Equality intentionally retains tied peaks.
        local_max = probabilities[class_id] == cv2.dilate(
            probabilities[class_id], np.ones((3, 3), np.uint8))
        ys, xs = np.where(local_max & (probabilities[class_id] >= threshold))
        if len(xs):
            scores = probabilities[class_id, ys, xs]
            order = np.argsort(-scores, kind="stable")[:topk]
            for index in order:
                y, x = int(ys[index]), int(xs[index])
                dx = float(sigmoid(offset_logits[class_id * 2, y, x]))
                dy = float(sigmoid(offset_logits[class_id * 2 + 1, y, x]))
                result.append({
                    "kind": kind,
                    "xy_norm": [(x + dx) / 96.0, (y + dy) / 96.0],
                    "confidence": float(scores[index]),
                    "class_id": class_id,
                    "grid_xy": [x, y],
                })
    return result


def map_a192_points(raw_points: list[dict], low: np.ndarray, high: np.ndarray,
                    crop_id: int) -> list[dict]:
    side = float(high[0] - low[0])
    output = []
    for point in raw_points:
        xy = np.asarray(low, dtype=np.float64) + np.asarray(point["xy_norm"], dtype=np.float64) * side
        output.append({
            "kind": point["kind"],
            "xy_full": xy.tolist(),
            "confidence": float(point["confidence"]),
            "crop_id": crop_id,
            "grid_xy": point["grid_xy"],
        })
    return output


def predict_a192(frame: np.ndarray, boxes: np.ndarray, request, threshold_center: float,
                 threshold_vertex: float, raw_dir: Path | None, frame_index: int):
    points: list[dict] = []
    raw_meta: list[dict] = []
    for crop_id, box in enumerate(boxes):
        low, high = square_bounds(box, 1.2)
        crop = crop_resize(frame, low, high, 192)
        outputs = invoke_outputs(request, direct_square_tensor(crop))
        heat = np.asarray(outputs[0][0], dtype=np.float32)
        offset = np.asarray(outputs[1][0], dtype=np.float32)
        if raw_dir is not None:
            raw_meta.append({"crop_id": crop_id, "low": low.tolist(), "high": high.tolist()})
            raw_meta[-1]["heat_key"] = f"heat_{crop_id}"
            raw_meta[-1]["offset_key"] = f"offset_{crop_id}"
        threshold_points = decode_a192(heat, offset, min(threshold_center, threshold_vertex))
        threshold_points = [p for p in threshold_points if p["confidence"] >= (
            threshold_center if p["kind"] == "center" else threshold_vertex)]
        points.extend(map_a192_points(threshold_points, low, high, crop_id))
        if raw_dir is not None:
            raw_dir.mkdir(parents=True, exist_ok=True)
            arrays = {f"heat_{crop_id}": heat, f"offset_{crop_id}": offset}
            raw_path = raw_dir / f"frame_{frame_index:06d}.npz"
            # Multiple ROIs are accumulated in one file below; this write is
            # replaced by the final call after the loop.
            if frame_index == -1:
                np.savez_compressed(raw_path, **arrays)
            else:
                raw_meta[-1]["_heat"] = heat
                raw_meta[-1]["_offset"] = offset
    if raw_dir is not None:
        arrays = {}
        serial_meta = []
        for item in raw_meta:
            arrays[item["heat_key"]] = item.pop("_heat")
            arrays[item["offset_key"]] = item.pop("_offset")
            serial_meta.append(item)
        raw_path = raw_dir / f"frame_{frame_index:06d}.npz"
        np.savez_compressed(raw_path, **arrays)
    return deduplicate_points(points, 2.0), raw_meta


def score(record: dict, points: list[dict]) -> dict:
    return {kind: match_points(
        [p["xy_original_px"] for p in record.get("points", []) if p["kind"] == kind],
        [p["xy_full"] for p in points if p["kind"] == kind],
    ) for kind in KINDS}


def aggregate(items: list[dict]) -> dict:
    def one(metrics: list[dict]) -> dict:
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


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--locator-xml", type=Path, required=True)
    parser.add_argument("--n384-xml", type=Path, required=True)
    parser.add_argument("--a192-xml", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--threads", type=int, choices=(1, 2, 4), default=4)
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--locator-confidence", type=float, default=0.45)
    parser.add_argument("--locator-nms-iou", type=float, default=0.50)
    parser.add_argument("--locator-size", type=int, default=256)
    parser.add_argument("--a-center-threshold", type=float, default=0.50)
    parser.add_argument("--a-vertex-threshold", type=float, default=0.50)
    parser.add_argument("--max-images", type=int)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("output must be new")
    records = [json.loads(line) for line in args.manifest.read_text(encoding="utf-8").splitlines() if line.strip()]
    records = sorted([r for r in records if r.get("split") == "development"], key=lambda r: str(r["sample_id"]))
    if args.max_images:
        records = records[:args.max_images]
    if not records:
        parser.error("manifest has no development records")
    import openvino as ov
    cv2.setNumThreads(1)
    core = ov.Core()
    _, locator_req = compile_graph(core, args.locator_xml, args.threads)
    _, n384_req = compile_graph(core, args.n384_xml, args.threads)
    _, a192_req = compile_graph(core, args.a192_xml, args.threads)
    for _ in range(args.warmup):
        invoke(locator_req, np.zeros((1, 3, args.locator_size, args.locator_size), np.float32))
        n384_req.infer({0: np.zeros((1, 3, 384, 384), np.float32)})
        a192_req.infer({0: np.zeros((1, 3, 192, 192), np.float32)})
    args.output.mkdir(parents=True)
    raw_dir = args.output / "a192_raw"
    reader = ImageReader(args.manifest.parent)
    rows = []
    try:
        for index, record in enumerate(records):
            frame = reader.read(record)
            t0 = time.perf_counter()
            locator_tensor, transform = letterbox(frame, (args.locator_size, args.locator_size))
            locator_raw = invoke(locator_req, locator_tensor)
            decoded_boxes, classes, scores = decode_yolo(locator_raw, args.locator_confidence, args.locator_nms_iou)
            keep = classes == 0
            boxes = restore_boxes(decoded_boxes[keep], transform, frame.shape[:2])
            box_scores = scores[keep]
            order = np.argsort(-box_scores, kind="stable")[:16]
            boxes, box_scores = boxes[order], box_scores[order]
            t1 = time.perf_counter()
            a_points, raw_meta = predict_a192(frame, boxes, a192_req, args.a_center_threshold,
                                              args.a_vertex_threshold, raw_dir, index)
            t2 = time.perf_counter()
            n_points = predict_n384_points(frame, boxes, n384_req)
            t3 = time.perf_counter()
            a_metrics = score(record, a_points)
            n_metrics = score(record, n_points)
            rows.append({
                "index": index,
                "sample_id": record["sample_id"],
                "video_id": record.get("video_id"),
                "roi_count": int(len(boxes)),
                "boxes_xyxy": boxes.tolist(),
                "box_scores": box_scores.tolist(),
                "a192_points": a_points,
                "n384_points": n_points,
                "a192_metrics": a_metrics,
                "n384_metrics": n_metrics,
                "timing_ms": {
                    "locator": (t1 - t0) * 1000.0,
                    "a192_points": (t2 - t1) * 1000.0,
                    "n384_points": (t3 - t2) * 1000.0,
                    "a192_pipeline": (t2 - t0) * 1000.0,
                    "n384_pipeline": (t3 - t0) * 1000.0,
                },
                "a192_raw_file": f"a192_raw/frame_{index:06d}.npz",
                "a192_raw_rois": raw_meta,
            })
            if (index + 1) % 50 == 0:
                print(json.dumps({"processed": index + 1, "total": len(records)}), flush=True)
    finally:
        reader.close()
    def branch_metrics(branch: str) -> dict:
        return aggregate([row[f"{branch}_metrics"] for row in rows])
    def timing(key: str) -> dict:
        return percentiles([row["timing_ms"][key] for row in rows])
    result = {
        "status": "COMPLETED",
        "manifest": str(args.manifest.resolve()),
        "frames": len(rows),
        "threads": args.threads,
        "locator": {"size": args.locator_size, "confidence": args.locator_confidence, "nms_iou": args.locator_nms_iou},
        "a192": {"input": 192, "center_threshold": args.a_center_threshold, "vertex_threshold": args.a_vertex_threshold,
                 "metrics": branch_metrics("a192")},
        "n384": {"input": 384, "metrics": branch_metrics("n384")},
        "timing_ms": {key: timing(key) for key in ("locator", "a192_points", "n384_points", "a192_pipeline", "n384_pipeline")},
        "scope": "decoded real images; locator predicted ROIs; no segmentation, pose, or facelet IoU",
    }
    (args.output / "rows.jsonl").write_text(
        "".join(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n" for row in rows), encoding="utf-8")
    (args.output / "summary.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
