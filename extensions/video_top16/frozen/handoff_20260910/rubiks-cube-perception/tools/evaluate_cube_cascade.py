#!/usr/bin/env python3
"""Evaluate predicted-box -> original-pixel ROI -> point/mask models.

This measures development vision components, never facelet identity, pose, or
the user's per-facelet IoU acceptance. GT is used only after inference. Missed
locator boxes retain every annotated point and mask pixel in the denominator.
"""
from __future__ import annotations

import argparse
from contextlib import ExitStack
import hashlib
import json
import math
from pathlib import Path
from time import perf_counter
from typing import Any, Mapping, Sequence
import zipfile

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment


KINDS = ("center", "vertex")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def write_json(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def percentiles(values: Sequence[float]) -> dict | None:
    if not values:
        return None
    a = np.asarray(values, dtype=float)
    return {"mean": float(a.mean()), "p50": float(np.percentile(a, 50)),
            "p95": float(np.percentile(a, 95)), "max": float(a.max())}


def select_development(records: Sequence[Mapping], limit: int | None = None) -> tuple[list, dict]:
    ids = [str(r["sample_id"]) for r in records]
    if len(ids) != len(set(ids)):
        raise ValueError("duplicate sample IDs in manifest")
    train = [r for r in records if r.get("split") == "train"]
    dev = sorted((r for r in records if r.get("split") == "development"), key=lambda r: str(r["sample_id"]))
    if not dev:
        raise ValueError("no development records")
    if any(r.get("video_id") in (None, "") for r in train + dev):
        raise ValueError("video group identity is required")
    train_groups = {str(r["video_id"]) for r in train}
    dev_groups = {str(r["video_id"]) for r in dev}
    if train_groups & dev_groups:
        raise ValueError("train/development video leakage")
    if limit is not None and limit < 1:
        raise ValueError("max-images must be positive")
    selected = dev if limit is None else dev[:limit]
    complete = bool(train) and len(selected) == len(dev)
    return selected, {
        "scope": "FULL_DEVELOPMENT_AS_DECLARED_BY_UNIFIED_MANIFEST" if complete else "PARTIAL_OR_UNVERIFIED_DEVELOPMENT_COMPLETENESS",
        "development_manifest_count": len(dev), "evaluated_count": len(selected),
        "train_manifest_count": len(train), "train_video_count": len(train_groups),
        "development_video_count": len(dev_groups), "train_development_video_overlap": 0,
        "independent_blind_test": False,
    }


class ImageReader:
    """Read original encoded images without extracting or modifying archives."""
    def __init__(self, manifest_parent: Path):
        self.parent = manifest_parent
        self.stack = ExitStack()
        self.zips: dict[str, zipfile.ZipFile] = {}

    def close(self):
        self.stack.close()

    def read(self, record: Mapping) -> np.ndarray:
        info = record["image"]
        local = info.get("local_path") or info.get("path")
        if local:
            path = Path(local)
            data = (path if path.is_absolute() else self.parent / path).read_bytes()
        elif info.get("zip_path") and info.get("member"):
            path = str(info["zip_path"])
            if path not in self.zips:
                self.zips[path] = self.stack.enter_context(zipfile.ZipFile(path))
            data = self.zips[path].read(info["member"])
        else:
            raise ValueError(f"{record['sample_id']}: no readable original image source")
        if info.get("sha256") and hashlib.sha256(data).hexdigest() != info["sha256"]:
            raise ValueError(f"{record['sample_id']}: image SHA-256 mismatch")
        frame = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
        expected = (int(record["image_height"]), int(record["image_width"]))
        if frame is None or frame.shape[:2] != expected:
            raise ValueError(f"{record['sample_id']}: decoded image dimensions mismatch")
        return frame


def box_iou(a: Sequence[float], b: Sequence[float]) -> float:
    a, b = np.asarray(a, float), np.asarray(b, float)
    inter = float(np.maximum(0, np.minimum(a[2:], b[2:]) - np.maximum(a[:2], b[:2])).prod())
    union = float(np.maximum(0, a[2:] - a[:2]).prod() + np.maximum(0, b[2:] - b[:2]).prod()) - inter
    return inter / union if union else 0.0


def predicted_rois(boxes: Sequence[Mapping], hw: tuple[int, int], margin: float = .25,
                   nms_iou: float = .7, max_rois: int = 16) -> list[dict]:
    """Deterministic GT-free NMS and floor/ceil cropping of original pixels."""
    h, w = hw
    if h < 1 or w < 1 or not math.isfinite(margin) or margin < 0 or max_rois < 1:
        raise ValueError("invalid ROI policy")
    valid = []
    for item in boxes:
        b = np.asarray(item["xyxy"], float)
        score = float(item["confidence"])
        if b.shape != (4,) or not np.isfinite(b).all() or not math.isfinite(score):
            raise ValueError("nonfinite or malformed locator prediction")
        b[[0, 2]] = np.clip(b[[0, 2]], 0, w)
        b[[1, 3]] = np.clip(b[[1, 3]], 0, h)
        if np.any(b[2:] <= b[:2]):
            continue
        valid.append({"xyxy": b.tolist(), "confidence": score})
    valid.sort(key=lambda p: (-p["confidence"], *p["xyxy"]))
    kept = []
    for item in valid:
        if any(box_iou(item["xyxy"], q["xyxy"]) > nms_iou for q in kept):
            continue
        b = np.asarray(item["xyxy"])
        delta = (b[2:] - b[:2]) * margin
        low = np.maximum([0, 0], np.floor(b[:2] - delta)).astype(int)
        high = np.minimum([w, h], np.ceil(b[2:] + delta)).astype(int)
        item["roi_xyxy"] = [*low.tolist(), *high.tolist()]
        item["crop_id"] = len(kept)
        kept.append(item)
        if len(kept) == max_rois:
            break
    return kept


def deduplicate_points(points: Sequence[Mapping], radius_px: float = 2.) -> list[dict]:
    """Merge same-kind predictions across overlapping crops, never using GT.

    Predictions within one crop are not suppressed here; they remain false
    positives if their own model NMS left duplicates. Highest confidence wins.
    """
    if not math.isfinite(radius_px) or radius_px < 0:
        raise ValueError("invalid point deduplication radius")
    ordered = sorted(points, key=lambda p: (-p["confidence"], p["kind"], *p["xy_full"], p["crop_id"]))
    kept = []
    for p in ordered:
        if not any(p["kind"] == q["kind"] and p["crop_id"] != q["crop_id"] and
                   np.linalg.norm(np.asarray(p["xy_full"]) - q["xy_full"]) <= radius_px for q in kept):
            kept.append(dict(p))
    return kept


def gated_assignment(cost: np.ndarray, allowed: np.ndarray) -> list[tuple[int, int]]:
    """Maximum cardinality first, minimum total cost second; explicit misses."""
    cost, allowed = np.asarray(cost, float), np.asarray(allowed, bool)
    if cost.shape != allowed.shape or cost.ndim != 2 or not np.isfinite(cost).all():
        raise ValueError("invalid assignment matrix")
    n, m = cost.shape
    if not n or not m:
        return []
    scale = max(1., float(np.abs(cost).max()))
    # Losing one match costs more than every possible real edge combined.
    penalty = (min(n, m) + 1) * (scale + 1)
    matrix = np.full((n + m, n + m), penalty * (n + m + 2))
    matrix[:n, :m] = np.where(allowed, cost, matrix[:n, :m])
    matrix[np.arange(n), m + np.arange(n)] = penalty
    matrix[n + np.arange(m), np.arange(m)] = penalty
    matrix[n:, m:] = 0
    rows, cols = linear_sum_assignment(matrix)
    return [(int(r), int(c)) for r, c in zip(rows, cols) if r < n and c < m and allowed[r, c]]


def match_points(gt: Sequence, pred: Sequence, radius_px: float = 20.) -> dict:
    gt, pred = np.asarray(gt, float).reshape(-1, 2), np.asarray(pred, float).reshape(-1, 2)
    distances = np.linalg.norm(gt[:, None] - pred[None, :], axis=2)
    matches = gated_assignment(distances, distances <= radius_px)
    errors = [float(distances[i, j]) for i, j in matches]
    out = {"ground_truth_count": len(gt), "prediction_count": len(pred), "matched_count": len(matches),
           "false_negative_count": len(gt) - len(matches), "false_positive_count": len(pred) - len(matches),
           "matches": [{"gt_index": i, "prediction_index": j, "distance_px": float(distances[i, j])} for i, j in matches],
           "matched_epe_px": percentiles(errors)}
    for threshold in (2., 5.):
        # Report separate threshold-optimal matches so PCK is not changed by
        # an arbitrary assignment involving less accurate 20px matches.
        tp = len(gated_assignment(distances, distances <= threshold))
        out[f"correct_at_{threshold:g}px"] = tp
        out[f"pck_at_{threshold:g}px"] = tp / len(gt) if len(gt) else None
    return out


def raster_gt(record: Mapping, hw: tuple[int, int]) -> np.ndarray | None:
    if not record.get("mask", {}).get("available"):
        return None
    h, w = hw
    raster = np.zeros(hw, np.uint8)
    for polygon in record["mask"].get("polygons_xy_normalized", []):
        p = np.asarray(polygon, float)
        if p.ndim != 2 or p.shape[1] != 2 or len(p) < 3 or not np.isfinite(p).all():
            raise ValueError("invalid GT polygon")
        p = np.rint(np.clip(p, 0, 1) * [w, h]).astype(np.int32)
        p[:, 0] = np.clip(p[:, 0], 0, w - 1)
        p[:, 1] = np.clip(p[:, 1], 0, h - 1)
        cv2.fillPoly(raster, [p], 1)
    return raster.astype(bool)


def score_frame(record: Mapping, rois: Sequence[Mapping], points: Sequence[Mapping], mask: np.ndarray) -> dict:
    metrics = {kind: match_points([p["xy_original_px"] for p in record.get("points", []) if p["kind"] == kind],
                                 [p["xy_full"] for p in points if p["kind"] == kind]) for kind in KINDS}
    gt_boxes = [p["bbox_xyxy"] for p in record.get("cube_instances", []) if p.get("bbox_xyxy") is not None]
    ious = np.asarray([[box_iou(g, p["xyxy"]) for p in rois] for g in gt_boxes]).reshape(len(gt_boxes), len(rois))
    matches = gated_assignment(1 - ious, ious >= .5)
    locator = {"ground_truth_count": len(gt_boxes), "prediction_count": len(rois), "matched_at_iou_0_5": len(matches),
               "false_negative_count": len(gt_boxes) - len(matches), "false_positive_count": len(rois) - len(matches),
               "gt_box_annotation_missing": not bool(gt_boxes)}
    gt_mask = raster_gt(record, mask.shape)
    mask_metrics = {"status": "NO_GT"}
    if gt_mask is not None:
        inter, union = int((gt_mask & mask).sum()), int((gt_mask | mask).sum())
        mask_metrics = {"status": "OK" if union else "EMPTY_GT_AND_PREDICTION_UNSCORABLE",
                        "intersection_px": inter, "union_px": union, "iou": inter / union if union else None,
                        "prediction_positive_px": int(mask.sum()), "gt_positive_px": int(gt_mask.sum())}
    return {"sample_id": record["sample_id"], "video_id": record.get("video_id"), "locator": locator,
            "point_metrics": metrics, "mask_metrics": mask_metrics, "predicted_rois": list(rois),
            "predicted_points": list(points), "facelet_acceptance": "NOT_EVALUATED"}


def aggregate(rows: Sequence[Mapping]) -> dict:
    def points_summary(items):
        counts = {key: sum(m[key] for m in items) for key in
                  ("ground_truth_count", "prediction_count", "matched_count", "false_negative_count", "false_positive_count", "correct_at_2px", "correct_at_5px")}
        counts["precision_at_20px"] = counts["matched_count"] / counts["prediction_count"] if counts["prediction_count"] else None
        counts["recall_at_20px"] = counts["matched_count"] / counts["ground_truth_count"] if counts["ground_truth_count"] else None
        for t in (2, 5):
            counts[f"pck_at_{t}px"] = counts[f"correct_at_{t}px"] / counts["ground_truth_count"] if counts["ground_truth_count"] else None
            counts[f"precision_at_{t}px"] = counts[f"correct_at_{t}px"] / counts["prediction_count"] if counts["prediction_count"] else None
        counts["matched_epe_px"] = percentiles([p["distance_px"] for m in items for p in m["matches"]])
        return counts
    masks = [r["mask_metrics"] for r in rows if r["mask_metrics"]["status"] == "OK"]
    union = sum(m["union_px"] for m in masks)
    locator = {k: sum(r["locator"][k] for r in rows) for k in
               ("ground_truth_count", "prediction_count", "matched_at_iou_0_5", "false_negative_count", "false_positive_count")}
    return {"points": {**{k: points_summary([r["point_metrics"][k] for r in rows]) for k in KINDS},
                       "combined": points_summary([r["point_metrics"][k] for r in rows for k in KINDS])},
            "locator": locator,
            "mask": {"scorable_frame_count": len(masks), "missing_gt_frame_count": sum(r["mask_metrics"]["status"] == "NO_GT" for r in rows),
                     "empty_prediction_frame_count": sum(m["prediction_positive_px"] == 0 for m in masks),
                     "micro_union_iou": sum(m["intersection_px"] for m in masks) / union if union else None,
                     "frame_union_iou": percentiles([m["iou"] for m in masks])}}


def result_boxes(result) -> list[dict]:
    if result.boxes is None:
        return []
    xy = result.boxes.xyxy.detach().cpu().numpy()
    labels = result.boxes.cls.detach().cpu().numpy()
    conf = result.boxes.conf.detach().cpu().numpy()
    if (xy.shape != (len(labels), 4) or conf.shape != labels.shape or not np.isfinite(xy).all()
            or not np.isfinite(labels).all() or not np.isfinite(conf).all()
            or not np.equal(labels, np.rint(labels)).all()):
        raise ValueError("nonfinite or malformed detector result")
    return [{"xyxy": b.tolist(), "class_id": int(k), "confidence": float(s)} for b, k, s in zip(xy, labels, conf)]


def run(args) -> dict:
    import torch
    from ultralytics import YOLO
    records = [json.loads(s) for s in args.manifest.read_text(encoding="utf-8").splitlines() if s.strip()]
    selected, coverage = select_development(records, args.max_images)
    models = {name: YOLO(str(getattr(args, name))) for name in ("locator", "points", "segmentation")}
    torch.set_num_threads(args.threads)
    mapping = {int(p.split(":")[0]): p.split(":")[1] for p in args.point_class_map.split(",")}
    expected_classes = {"locator": {args.locator_class: "cube"}, "points": mapping,
                        "segmentation": {args.segmentation_class: "cube"}}
    for role, expected in expected_classes.items():
        names = models[role].names
        if any(str(names.get(index, "")).lower() != label for index, label in expected.items()):
            raise ValueError(f"{role} model class names disagree with requested mapping: {names}")
    args.output.mkdir(parents=True, exist_ok=False)
    reader = ImageReader(args.manifest.parent)
    rows = []
    common = dict(device=args.device, verbose=False, rect=False, iou=.7, half=False)
    def predict(name, frame, size):
        return models[name].predict(frame, imgsz=size, conf=args.locator_confidence if name == "locator" else args.confidence,
                                    retina_masks=name == "segmentation", max_det=300, **common)[0]
    try:
        with (args.output / "frames.jsonl").open("w", encoding="utf-8") as stream:
            for index, record in enumerate(selected):
                frame = reader.read(record)
                start = perf_counter()
                loc = predict("locator", frame, args.locator_size)
                located = perf_counter()
                rois = predicted_rois([b for b in result_boxes(loc) if b["class_id"] == args.locator_class], frame.shape[:2], args.margin)
                points, full_mask = [], np.zeros(frame.shape[:2], bool)
                crop_trace = []
                for roi in rois:
                    x0, y0, x1, y1 = roi["roi_xyxy"]
                    crop = np.ascontiguousarray(frame[y0:y1, x0:x1])
                    point_output = predict("points", crop, args.roi_size)
                    for b in result_boxes(point_output):
                        if b["class_id"] not in mapping:
                            continue
                        xy = (np.asarray(b["xyxy"][:2]) + b["xyxy"][2:]) / 2 + [x0, y0]
                        if not np.isfinite(xy).all() or not (x0 <= xy[0] <= x1 and y0 <= xy[1] <= y1):
                            raise ValueError("point output is not in original crop coordinates")
                        points.append({"kind": mapping[b["class_id"]], "xy_full": xy.tolist(),
                                       "confidence": b["confidence"], "crop_id": roi["crop_id"]})
                    segmentation = predict("segmentation", crop, args.roi_size)
                    masks = segmentation.masks
                    count = 0
                    if masks is not None:
                        raster = masks.data.detach().cpu().numpy()
                        if raster.ndim != 3 or tuple(raster.shape[1:]) != crop.shape[:2] or not np.isfinite(raster).all():
                            raise ValueError("retina mask output is not restored to original crop coordinates")
                        mask_boxes = result_boxes(segmentation)
                        selected_masks = [i for i, b in enumerate(mask_boxes) if b["class_id"] == args.segmentation_class]
                        count = len(selected_masks)
                        if count:
                            full_mask[y0:y1, x0:x1] |= (raster[selected_masks] >= .5).any(axis=0)
                    crop_trace.append({"crop_id": roi["crop_id"], "mask_instance_count": count})
                merged = deduplicate_points(points, args.point_dedupe_px)
                finished = perf_counter()
                row = score_frame(record, rois, merged, full_mask)
                row.update({"raw_point_prediction_count": len(points), "cross_crop_duplicate_removed_count": len(points) - len(merged),
                            "crop_trace": crop_trace, "timing_ms": {"locator": (located - start) * 1000,
                            "fresh_cascade": (finished - start) * 1000}})
                rows.append(row)
                stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
                stream.flush()
                if (index + 1) % 25 == 0:
                    print(json.dumps({"evaluated": index + 1, "total": len(selected)}), flush=True)
    finally:
        reader.close()
    summary = {"schema_version": "cube-predicted-roi-cascade-development-v1", "status": "COMPLETED",
               "coverage": coverage, "quality_scope": "REAL_DEVELOPMENT_VISION_COMPONENTS_ONLY",
               "facelet_acceptance": "NOT_EVALUATED_NO_INDEPENDENT_FACELET_GT", "gt_used_for_crop_selection": False,
               "manifest": {"path": str(args.manifest.resolve()), "sha256": sha256_file(args.manifest)},
               "models": {k: {"path": str(getattr(args, k)), "sha256": sha256_file(getattr(args, k))} for k in models},
               "configuration": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
               "metrics": aggregate(rows), "timing": {"device": args.device, "threads": args.threads,
               "scope": "OFFLINE_COMPONENT_DIAGNOSTIC_INCLUDES_FIRST_INFERENCE_NO_SPEED_ACCEPTANCE",
               "notebook_cpu_speed_acceptance": False, "fresh_cascade_ms": percentiles([r["timing_ms"]["fresh_cascade"] for r in rows])},
               "point_matching_policy": "maximum-cardinality same-kind matching independently at 2/5px; EPE/FP/FN at20px; allGT retained",
               "frames_sha256": sha256_file(args.output / "frames.jsonl")}
    write_json(args.output / "summary.json", summary)
    return summary


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("manifest", "locator", "points", "segmentation", "output"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--device", default="cpu")
    p.add_argument("--threads", type=int, choices=(1, 2, 4), default=2)
    p.add_argument("--max-images", type=int)
    p.add_argument("--locator-size", type=int, default=320)
    p.add_argument("--roi-size", type=int, default=256)
    p.add_argument("--margin", type=float, default=.25)
    p.add_argument("--confidence", type=float, default=.25)
    p.add_argument("--locator-confidence", type=float, default=.25)
    p.add_argument("--locator-class", type=int, default=0)
    p.add_argument("--segmentation-class", type=int, default=0)
    p.add_argument("--point-class-map", default="0:center,1:vertex", help="Legacy cp_detect_v6.pt: 1:center,2:vertex")
    p.add_argument("--point-dedupe-px", type=float, default=2.)
    args = p.parse_args(argv)
    for name in ("manifest", "locator", "points", "segmentation"):
        if not getattr(args, name).is_file():
            p.error(f"missing {name}: {getattr(args, name)}")
    if args.output.exists():
        p.error("output must be a new directory")
    if (args.max_images is not None and args.max_images < 1) or min(args.locator_size, args.roi_size) < 32:
        p.error("invalid image count or model input size")
    if not 0 <= args.margin <= 1 or not 0 < args.confidence < 1 or not 0 < args.locator_confidence < 1 or not 0 <= args.point_dedupe_px <= 5:
        p.error("invalid confidence/margin/deduplication threshold")
    try:
        mapping = dict((int(k), v) for k, v in (part.split(":") for part in args.point_class_map.split(",")))
        if set(mapping.values()) != set(KINDS) or len(mapping) != 2:
            raise ValueError()
    except ValueError:
        p.error("point-class-map must map exactly two distinct classes to center and vertex")
    return args


if __name__ == "__main__":
    result = run(parse_args())
    print(json.dumps({"status": result["status"], "coverage": result["coverage"], "metrics": result["metrics"]}, ensure_ascii=False), flush=True)
