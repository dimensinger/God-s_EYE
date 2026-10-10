#!/usr/bin/env python3
"""Compare legacy full-frame m against locator -> ROI384 -> aligned n on CPU."""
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

from tools.evaluate_cube_cascade import ImageReader, deduplicate_points, percentiles
from tools.prepare_aligned_roi_dataset import crop_resize, square_bounds
from core.perception.yolo_detector_cpu import numpy_classwise_nms


def write_json(path: Path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def letterbox(image: np.ndarray, input_hw: tuple[int, int]):
    ih, iw = input_hw
    h, w = image.shape[:2]
    gain = min(ih / h, iw / w)
    nw, nh = round(w * gain), round(h * gain)
    resized = cv2.resize(image, (nw, nh), interpolation=cv2.INTER_LINEAR) if (nw, nh) != (w, h) else image
    dw, dh = (iw - nw) / 2, (ih - nh) / 2
    left, right = round(dw - 0.1), round(dw + 0.1)
    top, bottom = round(dh - 0.1), round(dh + 0.1)
    padded = cv2.copyMakeBorder(resized, top, bottom, left, right, cv2.BORDER_CONSTANT, value=(114, 114, 114))
    if padded.shape[:2] != input_hw:
        raise RuntimeError("letterbox shape mismatch")
    tensor = np.ascontiguousarray(padded[:, :, ::-1].transpose(2, 0, 1), dtype=np.float32)
    tensor *= np.float32(1 / 255)
    return tensor[None], (gain, left, top)


def direct_square_tensor(image: np.ndarray):
    tensor = np.ascontiguousarray(image[:, :, ::-1].transpose(2, 0, 1), dtype=np.float32)
    tensor *= np.float32(1 / 255)
    return tensor[None]


def decode(raw: np.ndarray, confidence=0.25, nms_iou=0.7):
    if raw.ndim != 3 or raw.shape[0] != 1 or raw.shape[1] < 5 or not np.isfinite(raw).all():
        raise ValueError(f"invalid YOLO output {raw.shape}")
    rows = raw[0].T
    class_ids = rows[:, 4:].argmax(axis=1)
    scores = rows[np.arange(len(rows)), 4 + class_ids]
    keep_conf = scores > confidence
    rows, class_ids, scores = rows[keep_conf], class_ids[keep_conf], scores[keep_conf]
    boxes = np.concatenate((rows[:, :2] - rows[:, 2:4] / 2, rows[:, :2] + rows[:, 2:4] / 2), axis=1)
    kept, audit = numpy_classwise_nms(boxes, scores, class_ids, iou_threshold=nms_iou, max_det=300)
    if audit["max_det_truncation_occurred"]:
        raise RuntimeError("NMS exceeded max_det")
    return boxes[kept], class_ids[kept], scores[kept]


def restore_boxes(boxes, transform, image_hw):
    gain, left, top = transform
    result = np.asarray(boxes, dtype=np.float64).copy()
    result[:, [0, 2]] = (result[:, [0, 2]] - left) / gain
    result[:, [1, 3]] = (result[:, [1, 3]] - top) / gain
    h, w = image_hw
    result[:, [0, 2]] = result[:, [0, 2]].clip(0, w)
    result[:, [1, 3]] = result[:, [1, 3]].clip(0, h)
    return result


def compile_graph(core, xml: Path, threads: int):
    import openvino as ov
    compiled = core.compile_model(str(xml), "CPU", {
        "PERFORMANCE_HINT": "LATENCY", "NUM_STREAMS": 1,
        "INFERENCE_NUM_THREADS": threads, "INFERENCE_PRECISION_HINT": "f32",
    })
    if compiled.get_property("INFERENCE_PRECISION_HINT") != ov.Type.f32:
        raise RuntimeError("OpenVINO did not honor FP32")
    return compiled, compiled.create_infer_request()


def invoke(request, tensor):
    request.infer({0: tensor}, share_inputs=True)
    return request.get_output_tensor(0).data.copy()


def run_legacy(frame, request):
    t0 = time.perf_counter()
    tensor, _ = letterbox(frame, (576, 1024))
    t1 = time.perf_counter()
    raw = invoke(request, tensor)
    t2 = time.perf_counter()
    boxes, classes, scores = decode(raw)
    t3 = time.perf_counter()
    return {
        "preprocess": (t1 - t0) * 1000, "network": (t2 - t1) * 1000,
        "postprocess": (t3 - t2) * 1000, "total": (t3 - t0) * 1000,
        "detections": len(boxes), "point_detections": int(np.isin(classes, [1, 2]).sum()),
    }


def run_cascade(frame, locator_request, point_request):
    t0 = time.perf_counter()
    locator_tensor, transform = letterbox(frame, (320, 320))
    t1 = time.perf_counter()
    locator_raw = invoke(locator_request, locator_tensor)
    t2 = time.perf_counter()
    boxes, classes, scores = decode(locator_raw)
    boxes = restore_boxes(boxes[classes == 0], transform, frame.shape[:2])
    scores = scores[classes == 0]
    order = np.argsort(-scores, kind="stable")[:16]
    boxes = boxes[order]
    t3 = time.perf_counter()
    point_network = 0.0
    point_post = 0.0
    points = []
    for crop_id, box in enumerate(boxes):
        low, high = square_bounds(box, 1.2)
        crop = crop_resize(frame, low, high, 384)
        tensor = direct_square_tensor(crop)
        stamp = time.perf_counter()
        raw = invoke(point_request, tensor)
        after_network = time.perf_counter()
        point_boxes, point_classes, point_scores = decode(raw)
        after_post = time.perf_counter()
        point_network += after_network - stamp
        point_post += after_post - after_network
        side = float(high[0] - low[0])
        centers = (point_boxes[:, :2] + point_boxes[:, 2:]) * 0.5
        centers = np.asarray(low, dtype=np.float64) + centers * (side / 384.0)
        for xy, class_id, score in zip(centers, point_classes, point_scores):
            if class_id in (1, 2):
                points.append({"kind": "center" if class_id == 1 else "vertex",
                               "xy_full": xy.tolist(), "confidence": float(score),
                               "crop_id": crop_id})
    stamp = time.perf_counter()
    merged = deduplicate_points(points, 2.0)
    point_post += time.perf_counter() - stamp
    done = time.perf_counter()
    return {
        "locator_preprocess": (t1 - t0) * 1000,
        "locator_network": (t2 - t1) * 1000,
        "locator_postprocess": (t3 - t2) * 1000,
        "roi_prepare_and_point_preprocess": (done - t3 - point_network - point_post) * 1000,
        "point_network_all_rois": point_network * 1000,
        "point_postprocess_all_rois": point_post * 1000,
        "total": (done - t0) * 1000,
        "roi_count": len(boxes), "point_detections": len(merged),
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--legacy-xml", type=Path, required=True)
    p.add_argument("--locator-xml", type=Path, required=True)
    p.add_argument("--points-xml", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--threads", type=int, choices=(1, 2, 4), default=4)
    p.add_argument("--warmup", type=int, default=10)
    p.add_argument("--max-images", type=int)
    args = p.parse_args()
    if args.output.exists():
        p.error("output must be new")
    for key in ("manifest", "legacy_xml", "locator_xml", "points_xml"):
        if not getattr(args, key).is_file():
            p.error(f"missing {key}: {getattr(args, key)}")
    records = [json.loads(line) for line in args.manifest.read_text(encoding="utf-8").splitlines() if line.strip()]
    records = [r for r in records if r.get("split") == "development"]
    if args.max_images:
        records = records[:args.max_images]
    import openvino as ov
    cv2.setNumThreads(1)
    core = ov.Core()
    _, legacy_request = compile_graph(core, args.legacy_xml, args.threads)
    _, locator_request = compile_graph(core, args.locator_xml, args.threads)
    _, point_request = compile_graph(core, args.points_xml, args.threads)
    for _ in range(args.warmup):
        invoke(legacy_request, np.zeros((1, 3, 576, 1024), np.float32))
        invoke(locator_request, np.zeros((1, 3, 320, 320), np.float32))
        invoke(point_request, np.zeros((1, 3, 384, 384), np.float32))
    reader = ImageReader(args.manifest.parent)
    rows = []
    try:
        for index, record in enumerate(records):
            stamp = time.perf_counter()
            frame = reader.read(record)
            decode_ms = (time.perf_counter() - stamp) * 1000
            if index % 2:
                cascade = run_cascade(frame, locator_request, point_request)
                legacy = run_legacy(frame, legacy_request)
            else:
                legacy = run_legacy(frame, legacy_request)
                cascade = run_cascade(frame, locator_request, point_request)
            rows.append({"sample_id": record["sample_id"], "decode_ms": decode_ms,
                         "legacy": legacy, "cascade": cascade})
            if (index + 1) % 50 == 0:
                print(json.dumps({"processed": index + 1, "total": len(records)}), flush=True)
    finally:
        reader.close()
    def summary(branch):
        keys = [k for k, v in rows[0][branch].items() if isinstance(v, float)]
        return {key + "_ms": percentiles([row[branch][key] for row in rows]) for key in keys}
    result = {
        "status": "COMPLETED", "device": "CPU", "threads": args.threads,
        "frames": len(rows), "warmup": args.warmup,
        "legacy": {"input": [1, 3, 576, 1024], **summary("legacy")},
        "cascade": {"locator_input": [1, 3, 320, 320], "points_input": [1, 3, 384, 384],
                    "crop_scale": 1.2, **summary("cascade"),
                    "roi_count": percentiles([row["cascade"]["roi_count"] for row in rows])},
        "decode_ms": percentiles([row["decode_ms"] for row in rows]),
        "timing_scope": "decoded BGR frame through FP32 OpenVINO preprocessing, inference, NMS and ROI mapping; segmentation and pose excluded",
        "order_policy": "legacy/cascade execution order alternates by frame after equal warmup",
    }
    result["legacy"]["encoded_frame_total_ms"] = percentiles(
        [row["decode_ms"] + row["legacy"]["total"] for row in rows])
    result["cascade"]["encoded_frame_total_ms"] = percentiles(
        [row["decode_ms"] + row["cascade"]["total"] for row in rows])
    result["speedup_total_p50"] = result["legacy"]["total_ms"]["p50"] / result["cascade"]["total_ms"]["p50"]
    result["speedup_total_p95"] = result["legacy"]["total_ms"]["p95"] / result["cascade"]["total_ms"]["p95"]
    args.output.mkdir(parents=True)
    write_json(args.output / "frames.json", rows)
    write_json(args.output / "summary.json", result)
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
