#!/usr/bin/env python3
"""Compare the legacy point detector on full images and GT-defined ROIs.

No segmentation model is loaded. GT boxes define diagnostic crops only and
never select predictions or tune per-image behavior.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import json
import math
import os
from pathlib import Path
import sys
from time import perf_counter

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
ULTRALYTICS_CONFIG = ROOT / "artifacts" / "aligned_roi_v1" / "ultralytics_config"
ULTRALYTICS_CONFIG.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("YOLO_CONFIG_DIR", str(ULTRALYTICS_CONFIG))

from tools.evaluate_cube_cascade import (  # noqa: E402
    ImageReader,
    aggregate,
    deduplicate_points,
    result_boxes,
    score_frame,
)
POINT_CLASSES = {1: "center", 2: "vertex"}


def _points_inside_box(points, box, padding_ratio=0.04):
    points = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    if not len(points):
        return np.zeros(0, dtype=bool)
    x1, y1, x2, y2 = np.asarray(box, dtype=np.float64)
    margin = padding_ratio * max(x2 - x1, y2 - y1)
    return (
        (points[:, 0] >= x1 - margin)
        & (points[:, 0] <= x2 + margin)
        & (points[:, 1] >= y1 - margin)
        & (points[:, 1] <= y2 + margin)
    )


def _select_cube_box(cube_boxes, cube_confidence, points, vertex_mask, center_mask, width, height, previous_box):
    if not len(cube_boxes):
        return None
    image_diagonal = max(float(np.hypot(width, height)), 1.0)
    previous_center = None if previous_box is None else (previous_box[:2] + previous_box[2:]) / 2
    image_center = np.asarray([width / 2, height / 2])
    ranked = []
    for box, confidence in zip(cube_boxes, cube_confidence):
        inside = _points_inside_box(points, box)
        vertices = int(np.sum(inside & vertex_mask))
        centers = int(np.sum(inside & center_mask))
        box_center = (box[:2] + box[2:]) / 2
        reference = previous_center if previous_center is not None else image_center
        motion = float(np.linalg.norm(box_center - reference) / image_diagonal)
        clipped = int(box[0] <= 1 or box[1] <= 1 or box[2] >= width - 1 or box[3] >= height - 1)
        eligible = int(not (vertices >= 3 or centers >= 3))
        ranked.append(((eligible, clipped, -(vertices + centers), motion, -float(confidence)), box))
    return np.asarray(min(ranked, key=lambda item: item[0])[1], dtype=np.float64)


def write_json(path: Path, value) -> None:
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def expanded_square_crop(frame: np.ndarray, box, scale: float):
    """Crop an expanded square, padding outside the image with value 114."""
    h, w = frame.shape[:2]
    box = np.asarray(box, dtype=np.float64)
    if box.shape != (4,) or not np.isfinite(box).all() or np.any(box[2:] <= box[:2]):
        raise ValueError("invalid GT cube box")
    center = (box[:2] + box[2:]) * 0.5
    side = float(max(box[2] - box[0], box[3] - box[1]) * scale)
    low = np.floor(center - side * 0.5).astype(int)
    high = np.ceil(center + side * 0.5).astype(int)
    if np.any(high <= low):
        raise ValueError("empty expanded crop")
    crop = np.full((int(high[1] - low[1]), int(high[0] - low[0]), 3), 114, np.uint8)
    source_low = np.maximum(low, [0, 0])
    source_high = np.minimum(high, [w, h])
    target_low = source_low - low
    target_high = target_low + source_high - source_low
    if np.all(source_high > source_low):
        crop[target_low[1] : target_high[1], target_low[0] : target_high[0]] = frame[
            source_low[1] : source_high[1], source_low[0] : source_high[0]
        ]
    return np.ascontiguousarray(crop), low.tolist(), high.tolist()


def point_predictions(result, offset=(0, 0), crop_id=0):
    output = []
    for box in result_boxes(result):
        if box["class_id"] not in POINT_CLASSES:
            continue
        xyxy = np.asarray(box["xyxy"], dtype=float)
        xy = (xyxy[:2] + xyxy[2:]) * 0.5 + np.asarray(offset)
        output.append(
            {
                "kind": POINT_CLASSES[box["class_id"]],
                "xy_full": xy.tolist(),
                "confidence": box["confidence"],
                "crop_id": crop_id,
            }
        )
    return output


def legacy_full_predictions(result, shape):
    boxes = result_boxes(result)
    if not boxes:
        return [], []
    xyxy = np.asarray([box["xyxy"] for box in boxes], dtype=float)
    labels = np.asarray([box["class_id"] for box in boxes], dtype=int)
    confidence = np.asarray([box["confidence"] for box in boxes], dtype=float)
    point_centers = (xyxy[:, :2] + xyxy[:, 2:]) * 0.5
    vertex = labels == 2
    center = labels == 1
    cube = labels == 0
    h, w = shape[:2]
    selected = _select_cube_box(
        xyxy[cube],
        confidence[cube],
        point_centers,
        vertex,
        center,
        w,
        h,
        None,
    )
    keep = vertex | center
    if selected is not None:
        keep &= _points_inside_box(point_centers, selected)
    points = []
    for index in np.flatnonzero(keep):
        points.append(
            {
                "kind": POINT_CLASSES[int(labels[index])],
                "xy_full": point_centers[index].tolist(),
                "confidence": float(confidence[index]),
                "crop_id": 0,
            }
        )
    rois = [] if selected is None else [{"xyxy": selected.tolist(), "confidence": None}]
    return points, rois


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--max-images", type=int)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--full-size", type=int, default=1024)
    parser.add_argument("--roi-sizes", default="256,384,512,640")
    parser.add_argument("--roi-scales", default="1.10,1.20,1.30")
    parser.add_argument("--confidence", type=float, default=0.25)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("output must be a new directory")
    args.roi_sizes = tuple(int(value) for value in args.roi_sizes.split(","))
    args.roi_scales = tuple(float(value) for value in args.roi_scales.split(","))
    if (
        not args.manifest.is_file()
        or not args.model.is_file()
        or not args.roi_sizes
        or not args.roi_scales
        or any(size < 32 for size in args.roi_sizes)
        or any(not math.isfinite(scale) or scale <= 1 for scale in args.roi_scales)
    ):
        parser.error("invalid inputs")
    return args


def main():
    args = parse_args()
    import torch
    from ultralytics import YOLO

    torch.set_num_threads(args.threads)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass
    cv2.setNumThreads(1)
    records = [
        json.loads(line)
        for line in args.manifest.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    records = [row for row in records if row.get("split") == "development"]
    records.sort(key=lambda row: str(row["sample_id"]))
    if args.max_images is not None:
        records = records[: args.max_images]
    if not records:
        raise ValueError("no development records")
    if any(not row.get("cube_instances") for row in records):
        raise ValueError("every diagnostic record needs a GT cube box")

    args.output.mkdir(parents=True, exist_ok=False)
    model = YOLO(str(args.model))
    if {int(key): str(value).lower() for key, value in model.names.items()} != {
        0: "cube",
        1: "center",
        2: "vertex",
    }:
        raise ValueError(f"unexpected model classes: {model.names}")
    common = {
        "device": args.device,
        "verbose": False,
        "rect": False,
        "iou": 0.7,
        "half": False,
        "conf": args.confidence,
        "max_det": 300,
    }
    first_reader = ImageReader(args.manifest.parent)
    try:
        warm = first_reader.read(records[0])
        for _ in range(args.warmup):
            model.predict(warm, imgsz=args.full_size, **common)
    finally:
        first_reader.close()
    torch.set_num_threads(args.threads)
    cv2.setNumThreads(1)

    configs = [("B0_full1024", None, args.full_size)]
    configs.extend(
        (f"GTROI_scale{scale:.2f}_size{size}", scale, size)
        for scale in args.roi_scales
        for size in args.roi_sizes
    )
    rows_by_config = defaultdict(list)
    reader = ImageReader(args.manifest.parent)
    try:
        with (args.output / "frames.jsonl").open("w", encoding="utf-8") as stream:
            for index, record in enumerate(records):
                frame = reader.read(record)
                for config_id, scale, size in configs:
                    started = perf_counter()
                    crop_trace = []
                    if scale is None:
                        result = model.predict(frame, imgsz=size, **common)[0]
                        points, rois = legacy_full_predictions(result, frame.shape)
                        raw_count = len(points)
                    else:
                        raw_points = []
                        rois = []
                        for crop_id, instance in enumerate(record["cube_instances"]):
                            crop, low, high = expanded_square_crop(
                                frame, instance["bbox_xyxy"], scale
                            )
                            result = model.predict(crop, imgsz=size, **common)[0]
                            crop_points = point_predictions(result, low, crop_id)
                            raw_points.extend(crop_points)
                            rois.append(
                                {
                                    "xyxy": instance["bbox_xyxy"],
                                    "roi_xyxy_unclipped": low + high,
                                    "confidence": None,
                                    "crop_id": crop_id,
                                }
                            )
                            crop_trace.append(
                                {
                                    "crop_id": crop_id,
                                    "shape": list(crop.shape[:2]),
                                    "point_count": len(crop_points),
                                }
                            )
                        raw_count = len(raw_points)
                        points = deduplicate_points(raw_points, radius_px=1.0)
                    elapsed = (perf_counter() - started) * 1000
                    score = score_frame(
                        record, rois, points, np.zeros(frame.shape[:2], dtype=bool)
                    )
                    score["config_id"] = config_id
                    score["timing_ms"] = elapsed
                    score["raw_point_prediction_count"] = raw_count
                    score["crop_trace"] = crop_trace
                    rows_by_config[config_id].append(score)
                    stream.write(
                        json.dumps(score, ensure_ascii=False, allow_nan=False) + "\n"
                    )
                stream.flush()
                if (index + 1) % 10 == 0:
                    print(
                        json.dumps(
                            {"evaluated_images": index + 1, "total": len(records)}
                        ),
                        flush=True,
                    )
    finally:
        reader.close()

    summaries = {}
    for config_id, scale, size in configs:
        rows = rows_by_config[config_id]
        metrics = aggregate(rows)
        timings = np.asarray([row["timing_ms"] for row in rows], dtype=float)
        summaries[config_id] = {
            "crop_scale": scale,
            "input_size": size,
            "metrics": metrics["points"],
            "timing_ms": {
                "p50": float(np.percentile(timings, 50)),
                "p95": float(np.percentile(timings, 95)),
                "mean": float(timings.mean()),
            },
        }
    summary = {
        "schema": "legacy-gt-roi-diagnostic-v1",
        "status": "COMPLETED",
        "segmentation_loaded": False,
        "gt_used_for_crop_selection": True,
        "quality_scope": "DEVELOPMENT_DIAGNOSTIC_NOT_BLIND",
        "evaluated_images": len(records),
        "model": str(args.model.resolve()),
        "configuration": {
            "device": args.device,
            "threads": args.threads,
            "confidence": args.confidence,
            "full_size": args.full_size,
            "roi_sizes": args.roi_sizes,
            "roi_scales": args.roi_scales,
            "warmup": args.warmup,
            "crop": "expanded square from original pixels, floor/ceil, value-114 padding",
            "point_deduplication_px": 1.0,
        },
        "results": summaries,
        "facelet_iou": "NOT_EVALUATED",
    }
    write_json(args.output / "summary.json", summary)
    print(json.dumps(summary, ensure_ascii=False, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
