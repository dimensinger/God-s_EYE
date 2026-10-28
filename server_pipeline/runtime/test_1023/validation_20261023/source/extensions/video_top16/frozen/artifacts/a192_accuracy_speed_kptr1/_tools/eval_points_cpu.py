#!/usr/bin/env python3
"""KPT-R1 point-model evaluation on original images (the contract metric).

Pipeline per frame, exactly as deployed:
    decoded BGR frame -> frozen locator (256/0.45/0.50, top16) -> square ROI
    (scale 1.2, floor/round, INTER_AREA to 192) -> point model -> 3x3 local-max
    peak + sigmoid(offset) decode -> per-class top32 -> original-pixel mapping
    -> cross-ROI dedup (same kind, radius 2px, highest confidence wins)

Metrics per class and combined, with the full original-image GT denominator:
PCK@2/5/20, precision@2/5/20, F1@5, FN@2/5/20, FP@2/5/20, matched-EPE
percentiles. Failures are split into MISS / FP / ROI_MISS / DUPLICATE /
WRONG_CLASS / GRID_OFF_BY_ONE / TAIL_GT.

New code only. The running workspace is imported read-only.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np

KINDS = ("center", "vertex")
KIND_INDEX = {name: i for i, name in enumerate(KINDS)}
THRESHOLDS = (2.0, 5.0, 20.0)


# --------------------------------------------------------------------- infra

def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def percentiles(values, extra=()) -> dict | None:
    if len(values) == 0:
        return None
    a = np.asarray(values, dtype=float)
    out = {"mean": float(a.mean()), "p50": float(np.percentile(a, 50)),
           "p90": float(np.percentile(a, 90)), "p95": float(np.percentile(a, 95)),
           "p99": float(np.percentile(a, 99)), "max": float(a.max()), "n": int(a.size)}
    for q in extra:
        out[f"p{q}"] = float(np.percentile(a, q))
    return out


def gated_assignment(cost: np.ndarray, allowed: np.ndarray) -> list[tuple[int, int]]:
    """Maximum cardinality first, minimum total cost second."""
    from scipy.optimize import linear_sum_assignment
    cost, allowed = np.asarray(cost, float), np.asarray(allowed, bool)
    n, m = cost.shape
    if not n or not m:
        return []
    scale = max(1.0, float(np.abs(cost).max()))
    penalty = (min(n, m) + 1) * (scale + 1)
    matrix = np.full((n + m, n + m), penalty * (n + m + 2))
    matrix[:n, :m] = np.where(allowed, cost, matrix[:n, :m])
    matrix[np.arange(n), m + np.arange(n)] = penalty
    matrix[n + np.arange(m), np.arange(m)] = penalty
    matrix[n:, m:] = 0
    rows, cols = linear_sum_assignment(matrix)
    return [(int(r), int(c)) for r, c in zip(rows, cols) if r < n and c < m and allowed[r, c]]


def letterbox(image: np.ndarray, size: int):
    ih = iw = size
    h, w = image.shape[:2]
    gain = min(ih / h, iw / w)
    nw, nh = round(w * gain), round(h * gain)
    resized = cv2.resize(image, (nw, nh), interpolation=cv2.INTER_LINEAR) if (nw, nh) != (w, h) else image
    dw, dh = (iw - nw) / 2, (ih - nh) / 2
    left, right = round(dw - 0.1), round(dw + 0.1)
    top, bottom = round(dh - 0.1), round(dh + 0.1)
    padded = cv2.copyMakeBorder(resized, top, bottom, left, right, cv2.BORDER_CONSTANT, value=(114, 114, 114))
    if padded.shape[:2] != (ih, iw):
        raise RuntimeError("letterbox shape mismatch")
    tensor = np.ascontiguousarray(padded[:, :, ::-1].transpose(2, 0, 1), dtype=np.float32)
    tensor *= np.float32(1 / 255)
    return tensor[None], (gain, left, top)


def square_bounds(box, scale: float):
    box = np.asarray(box, dtype=np.float64)
    centre = (box[:2] + box[2:]) / 2.0
    side = max(box[2] - box[0], box[3] - box[1]) * scale
    low = np.floor(centre - side / 2)
    return low, low + round(side)


def deployed_roi(box, hw, margin: float = 0.25):
    """Exact contract of tools/evaluate_cube_cascade.predicted_rois.

    Clip the locator box to the frame, floor the low corner and ceil the high
    corner of a ``margin`` expansion, then drop a ROI that collapsed to a
    degenerate extent. This is the ROI convention the frozen locator and the
    A192 point model were both trained and evaluated with (see
    artifacts/locator_a192_v2/data/run001/points192/val_metadata.jsonl, whose
    crop_xyxy_unclipped matches floor/round of the 1.2 expanded box).
    """
    h, w = hw
    b = np.asarray(box, float).copy()
    b[[0, 2]] = np.clip(b[[0, 2]], 0, w)
    b[[1, 3]] = np.clip(b[[1, 3]], 0, h)
    delta = (b[2:] - b[:2]) * margin
    low = np.maximum([0, 0], np.floor(b[:2] - delta)).astype(int)
    high = np.minimum([w, h], np.ceil(b[2:] + delta)).astype(int)
    return low, high


def crop_resize(frame, low, high, size):
    """tools/prepare_aligned_roi_dataset.crop_resize byte-for-byte semantics."""
    h, w = frame.shape[:2]
    low = np.asarray(low, np.int64)
    high = np.asarray(high, np.int64)
    crop = np.full((int(high[1] - low[1]), int(high[0] - low[0]), 3), 114, np.uint8)
    source_low = np.maximum(low, [0, 0])
    source_high = np.minimum(high, [w, h])
    target_low = source_low - low
    target_high = target_low + source_high - source_low
    if np.all(source_high > source_low):
        crop[target_low[1]:target_high[1], target_low[0]:target_high[0]] = \
            frame[source_low[1]:source_high[1], source_low[0]:source_high[0]]
    return cv2.resize(crop, (size, size), interpolation=cv2.INTER_LINEAR)


def compile_graph(core, xml: Path, threads: int):
    import openvino as ov
    compiled = core.compile_model(str(xml), "CPU", {
        "PERFORMANCE_HINT": "LATENCY", "NUM_STREAMS": 1,
        "INFERENCE_NUM_THREADS": threads, "INFERENCE_PRECISION_HINT": "f32"})
    if compiled.get_property("INFERENCE_PRECISION_HINT") != ov.Type.f32:
        raise RuntimeError("OpenVINO did not honor FP32")
    return compiled, compiled.create_infer_request()


def nms_classwise(boxes, scores, classes, iou_threshold, max_det=300):
    keep_all = []
    for c in np.unique(classes):
        idx = np.where(classes == c)[0]
        order = idx[np.argsort(-scores[idx], kind="stable")]
        keep = []
        while order.size:
            i = order[0]
            keep.append(i)
            if order.size == 1:
                break
            rest = order[1:]
            xx0 = np.maximum(boxes[i, 0], boxes[rest, 0])
            yy0 = np.maximum(boxes[i, 1], boxes[rest, 1])
            xx1 = np.minimum(boxes[i, 2], boxes[rest, 2])
            yy1 = np.minimum(boxes[i, 3], boxes[rest, 3])
            inter = np.maximum(0.0, xx1 - xx0) * np.maximum(0.0, yy1 - yy0)
            area_i = max(0.0, boxes[i, 2] - boxes[i, 0]) * max(0.0, boxes[i, 3] - boxes[i, 1])
            area_r = np.maximum(0.0, boxes[rest, 2] - boxes[rest, 0]) * np.maximum(0.0, boxes[rest, 3] - boxes[rest, 1])
            union = area_i + area_r - inter
            iou = np.where(union > 0, inter / np.maximum(union, 1e-12), 0.0)
            order = rest[iou <= iou_threshold]
        keep_all.extend(keep)
    keep_all = np.asarray(sorted(keep_all), dtype=int)
    truncated = len(keep_all) > max_det
    return keep_all[:max_det], {"max_det_truncation_occurred": bool(truncated)}


def decode_detector(raw, confidence, nms_iou):
    rows = np.asarray(raw)[0].T
    class_ids = rows[:, 4:].argmax(axis=1)
    scores = rows[np.arange(len(rows)), 4 + class_ids]
    sel = scores > confidence
    rows, class_ids, scores = rows[sel], class_ids[sel], scores[sel]
    if not len(rows):
        return np.zeros((0, 4)), np.zeros(0, int), np.zeros(0)
    boxes = np.concatenate((rows[:, :2] - rows[:, 2:4] / 2, rows[:, :2] + rows[:, 2:4] / 2), axis=1)
    kept, audit = nms_classwise(boxes, scores, class_ids, nms_iou)
    if audit["max_det_truncation_occurred"]:
        raise RuntimeError("NMS exceeded max_det")
    return boxes[kept], class_ids[kept].astype(int), scores[kept]


def decode_l192_locator(outputs, locator_size: int, confidence: float, nms_iou: float):
    """Frozen L192 locator head: heatmap(1,1,48,48), offset(1,2,48,48), size(1,2,48,48).

    Same maths as tools/evaluate_aligned_roi_pipeline_cpu.predict_boxes with
    locator_format='l192' (softplus size in letterboxed pixels, then restore).
    """
    heat, offset, size = outputs
    heat = np.asarray(heat, np.float32)
    probability = sigmoid(heat[0, 0])
    peaks = (probability == cv2.dilate(probability, np.ones((3, 3), np.uint8))) & (probability >= confidence)
    ys, xs = np.where(peaks)
    if not len(ys):
        return np.zeros((0, 4)), np.zeros(0), np.zeros(0, int)
    scores = probability[ys, xs]
    order = np.argsort(-scores, kind="stable")[:32]
    ys, xs, scores = ys[order], xs[order], scores[order]
    hh, ww = probability.shape
    cx = (xs + sigmoid(np.asarray(offset)[0, 0, ys, xs])) * (locator_size / ww)
    cy = (ys + sigmoid(np.asarray(offset)[0, 1, ys, xs])) * (locator_size / hh)
    softplus = lambda x: np.log1p(np.exp(-np.abs(x))) + np.maximum(x, 0)
    bw = softplus(np.asarray(size)[0, 0, ys, xs]) * locator_size
    bh = softplus(np.asarray(size)[0, 1, ys, xs]) * locator_size
    boxes = np.column_stack((cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2))
    kept, _ = nms_classwise(boxes, scores, np.zeros(len(scores), np.int64), nms_iou, max_det=32)
    return boxes[kept], scores[kept], np.zeros(len(kept), int)


def restore_boxes(boxes, transform, image_hw):
    gain, left, top = transform
    out = np.asarray(boxes, dtype=np.float64).copy()
    if not len(out):
        return out
    out[:, [0, 2]] = (out[:, [0, 2]] - left) / gain
    out[:, [1, 3]] = (out[:, [1, 3]] - top) / gain
    h, w = image_hw
    out[:, [0, 2]] = out[:, [0, 2]].clip(0, w)
    out[:, [1, 3]] = out[:, [1, 3]].clip(0, h)
    return out


# ------------------------------------------------------------------ decoding

def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30.0, 30.0)))


def decode_point_output(heat: np.ndarray, offset: np.ndarray, threshold_center: float,
                        threshold_vertex: float, topk: int = 32):
    """heat (2,H,W) logits, offset (4,H,W). Returns normalized point records."""
    if heat.ndim != 3 or heat.shape[0] != 2:
        raise ValueError(f"unexpected heatmap shape {heat.shape}")
    if offset.shape[0] != 4:
        raise ValueError(f"unexpected offset shape {offset.shape}")
    probabilities = sigmoid(heat)
    height, width = heat.shape[-2:]
    out = []
    for class_id, kind in enumerate(KINDS):
        local_max = probabilities[class_id] == cv2.dilate(probabilities[class_id], np.ones((3, 3), np.uint8))
        ys, xs = np.where(local_max & (probabilities[class_id] >= min(threshold_center, threshold_vertex)))
        if not len(xs):
            continue
        scores = probabilities[class_id, ys, xs]
        order = np.argsort(-scores, kind="stable")[:topk]
        limit = threshold_center if kind == "center" else threshold_vertex
        for index in order:
            y, x = int(ys[index]), int(xs[index])
            if float(scores[index]) < limit:
                continue
            dx = float(sigmoid(np.asarray(offset[class_id * 2, y, x])))
            dy = float(sigmoid(np.asarray(offset[class_id * 2 + 1, y, x])))
            out.append({"kind": kind, "class_id": class_id,
                        "xy_norm": [(x + dx) / width, (y + dy) / height],
                        "confidence": float(scores[index]), "grid_xy": [x, y]})
    return out


def deduplicate_points(points, radius_px=2.0):
    ordered = sorted(points, key=lambda p: (-p["confidence"], p["kind"], *p["xy_full"], p["crop_id"]))
    kept = []
    for p in ordered:
        if not any(p["kind"] == q["kind"] and p["crop_id"] != q["crop_id"] and
                   np.linalg.norm(np.asarray(p["xy_full"]) - np.asarray(q["xy_full"])) <= radius_px for q in kept):
            kept.append(dict(p))
    return kept


# ------------------------------------------------------------------- scoring

def score_frame(record, points, roi_meta) -> dict:
    """Per-class counts plus an explicit failure taxonomy."""
    out = {}
    by_kind = defaultdict(list)
    for p in points:
        by_kind[p["kind"]].append(p)
    for kind in KINDS:
        gt = [np.asarray(q["xy_original_px"], float) for q in record.get("points", []) if q["kind"] == kind]
        pd = [np.asarray(p["xy_full"], float) for p in by_kind[kind]]
        gt_arr = np.asarray(gt, float).reshape(-1, 2)
        pd_arr = np.asarray(pd, float).reshape(-1, 2)
        distances = (np.linalg.norm(gt_arr[:, None] - pd_arr[None, :], axis=2)
                     if len(gt_arr) and len(pd_arr) else np.zeros((len(gt_arr), len(pd_arr))))
        entry = {"ground_truth_count": len(gt_arr), "prediction_count": len(pd_arr)}
        matches_by_r = {}
        for r in THRESHOLDS:
            m = gated_assignment(distances, distances <= r) if distances.size else []
            matches_by_r[r] = m
            key = f"{r:g}"
            entry[f"correct_at_{key}px"] = len(m)
            entry[f"pck_at_{key}px"] = len(m) / len(gt_arr) if len(gt_arr) else None
            entry[f"precision_at_{key}px"] = len(m) / len(pd_arr) if len(pd_arr) else None
            entry[f"epe_at_{key}px"] = [float(distances[i, j]) for i, j in m]
        entry["f1_at_5px"] = (2 * entry["correct_at_5px"] / (len(gt_arr) + len(pd_arr))
                              if (len(gt_arr) + len(pd_arr)) else None)
        matched20 = matches_by_r[20.0]
        entry["matched_epe_px"] = percentiles([distances[i, j] for i, j in matched20])
        matched5 = {i for i, _ in matches_by_r[5.0]}
        matched2 = {i for i, _ in matches_by_r[2.0]}
        # Failure taxonomy
        gt_inside_roi = np.zeros(len(gt_arr), bool)
        for low, high, _, _ in roi_meta:
            inside = ((gt_arr[:, 0] >= low[0]) & (gt_arr[:, 0] < high[0]) &
                      (gt_arr[:, 1] >= low[1]) & (gt_arr[:, 1] < high[1]))
            gt_inside_roi |= inside
        entry["roi_miss_gt"] = int((~gt_inside_roi).sum())
        entry["fn_at_2px"] = int(len(gt_arr) - len(matched2))
        entry["fn_at_5px"] = int(len(gt_arr) - len(matched5))
        entry["fn_at_20px"] = int(len(gt_arr) - len(matched20))
        pred_used = {j for _, j in matched20}
        entry["fp_at_2px"] = int(len(pd_arr) - len(matched2))
        entry["fp_at_5px"] = int(len(pd_arr) - len(matched5))
        entry["fp_at_20px"] = int(len(pd_arr) - len(matched20))
        entry["duplicate_fp_at_2px"] = int(sum(1 for j in range(len(pd_arr)) if j not in pred_used))
        entry["miss_gt_no_prediction"] = int(sum(1 for i in range(len(gt_arr)) if i not in matched2))
        entry["tail_gt_over_20px"] = entry["fn_at_20px"]
        # Grid diagnosis: for GT matched within 20px, was the peak on the right cell?
        grid_off = 0
        offset_ok = 0
        for i, j in matched20:
            p = by_kind[kind][j]
            gt_norm_x = (gt_arr[i][0] - float(p["crop_low"][0])) / float(p["crop_side_x"])
            gt_norm_y = (gt_arr[i][1] - float(p["crop_low"][1])) / float(p["crop_side_y"])
            cell = [int(min(95, max(0, gt_norm_x * 96))), int(min(95, max(0, gt_norm_y * 96)))]
            in_crop = 0 <= gt_norm_x < 1 and 0 <= gt_norm_y < 1
            if in_crop and cell != p["grid_xy"]:
                grid_off += 1
            elif in_crop and np.linalg.norm(gt_arr[i] - pd_arr[j]) <= 2.0:
                offset_ok += 1
        entry["matched_grid_wrong_cell"] = int(grid_off)
        entry["matched_correct_cell_and_2px"] = int(offset_ok)
        out[kind] = entry
    return out


def aggregate(rows, key) -> dict:
    acc = {}
    for kind in KINDS:
        totals = Counter()
        epe = []
        for row in rows:
            entry = row[key][kind]
            for name, value in entry.items():
                if name == "matched_epe_px":
                    continue
                if isinstance(value, (int, float)) and value is not None:
                    totals[name] += value
        gt, pred = totals["ground_truth_count"], totals["prediction_count"]
        result = dict(totals)
        result["pck_at_2px"] = totals["correct_at_2px"] / gt if gt else None
        result["pck_at_5px"] = totals["correct_at_5px"] / gt if gt else None
        result["pck_at_20px"] = totals["correct_at_20px"] / gt if gt else None
        result["precision_at_2px"] = totals["correct_at_2px"] / pred if pred else None
        result["precision_at_5px"] = totals["correct_at_5px"] / pred if pred else None
        result["precision_at_20px"] = totals["correct_at_20px"] / pred if pred else None
        result["recall_at_20px"] = totals["correct_at_20px"] / gt if gt else None
        result["f1_at_5px"] = 2 * totals["correct_at_5px"] / (gt + pred) if (gt + pred) else None
        acc[kind] = result
    combined = Counter()
    for kind in KINDS:
        for name, value in acc[kind].items():
            if isinstance(value, (int, float)) and value is not None and name not in (
                    "pck_at_2px", "pck_at_5px", "pck_at_20px", "precision_at_2px", "precision_at_5px",
                    "precision_at_20px", "recall_at_20px", "f1_at_5px"):
                combined[name] += value
    gt, pred = combined["ground_truth_count"], combined["prediction_count"]
    acc["combined"] = {**dict(combined),
                       "pck_at_2px": combined["correct_at_2px"] / gt if gt else None,
                       "pck_at_5px": combined["correct_at_5px"] / gt if gt else None,
                       "pck_at_20px": combined["correct_at_20px"] / gt if gt else None,
                       "precision_at_2px": combined["correct_at_2px"] / pred if pred else None,
                       "precision_at_5px": combined["correct_at_5px"] / pred if pred else None,
                       "precision_at_20px": combined["correct_at_20px"] / pred if pred else None,
                       "recall_at_20px": combined["correct_at_20px"] / gt if gt else None,
                       "f1_at_5px": 2 * combined["correct_at_5px"] / (gt + pred) if (gt + pred) else None}
    return acc


# ---------------------------------------------------------------------- main

class ImageReader:
    """Reads original encoded images from a manifest (local path or zip member)."""

    def __init__(self, manifest_parent: Path, root: Path | None = None):
        import zipfile
        self.parent = manifest_parent
        self.root = root
        self.zipfile = zipfile
        self.zips: dict[str, zipfile.ZipFile] = {}

    def close(self):
        for z in self.zips.values():
            z.close()

    def read(self, record) -> np.ndarray:
        info = record["image"]
        local = info.get("local_path") or info.get("path")
        if local:
            path = Path(local)
            if not path.is_absolute():
                path = self.parent / path
            if not path.is_file() and self.root is not None:
                path = self.root / Path(local).name
                if not path.is_file():
                    # last resort: search the evaluation packs by basename
                    for candidate in (self.root.parent / "evaluation_dev_full412" / "images",
                                      self.root.parent / "evaluation_dev" / "images"):
                        if (candidate / Path(local).name).is_file():
                            path = candidate / Path(local).name
                            break
            data = path.read_bytes()
        elif info.get("zip_path") and info.get("member"):
            key = str(info["zip_path"])
            if key not in self.zips:
                self.zips[key] = self.zipfile.ZipFile(key)
            data = self.zips[key].read(info["member"])
        else:
            raise ValueError(f"{record.get('sample_id')}: no readable original image source")
        if info.get("sha256") and hashlib.sha256(data).hexdigest() != info["sha256"]:
            raise ValueError(f"{record.get('sample_id')}: image SHA-256 mismatch")
        frame = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
        if frame is None or frame.shape[:2] != (int(record["image_height"]), int(record["image_width"])):
            raise ValueError(f"{record.get('sample_id')}: decoded image dimensions mismatch")
        return frame


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--manifest-root", type=Path, default=None, help="where relative image paths resolve")
    p.add_argument("--locator-xml", type=Path, required=True)
    p.add_argument("--points-xml", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--arm", required=True)
    p.add_argument("--threads", type=int, default=4)
    # The frozen locator export is a STATIC [1,3,192,192] graph. Its letterbox
    # must therefore be 192 to stay self-consistent; feeding 256 raises in
    # OpenVINO, so the historical cache entry point that passed 256 cannot have
    # produced these boxes. 192 is the audited value.
    p.add_argument("--locator-size", type=int, default=192)
    p.add_argument("--locator-confidence", type=float, default=0.45)
    p.add_argument("--locator-nms-iou", type=float, default=0.50)
    p.add_argument("--point-size", type=int, default=192)
    p.add_argument("--center-threshold", type=float, default=0.50)
    p.add_argument("--vertex-threshold", type=float, default=0.50)
    p.add_argument("--warmup", type=int, default=10)
    p.add_argument("--max-images", type=int)
    p.add_argument("--save-per-frame", action="store_true")
    p.add_argument("--offset-format", choices=("sigmoid", "signed"), default="sigmoid",
                   help="decoder contract; signed is the H10/H11 linear offset")
    p.add_argument("--locator-format", choices=("l192", "yolo"), default="l192",
                   help="l192 = frozen 3-head locator export; yolo = single 5xN detect tensor")
    p.add_argument("--roi-margin", type=float, default=0.25,
                   help="fractional expansion of the locator box before floor/ceil cropping")
    args = p.parse_args()
    if args.output.exists():
        p.error(f"output must be new: {args.output}")

    records = [json.loads(line) for line in args.manifest.read_text(encoding="utf-8").splitlines() if line.strip()]
    records = sorted([r for r in records if r.get("split") == "development"], key=lambda r: str(r["sample_id"]))
    if args.max_images:
        records = records[:args.max_images]

    import openvino as ov
    cv2.setNumThreads(1)
    core = ov.Core()
    _, locator_req = compile_graph(core, args.locator_xml, args.threads)
    _, points_req = compile_graph(core, args.points_xml, args.threads)
    for _ in range(args.warmup):
        locator_req.infer({0: np.zeros((1, 3, args.locator_size, args.locator_size), np.float32)})
        points_req.infer({0: np.zeros((1, 3, args.point_size, args.point_size), np.float32)})

    reader = ImageReader(args.manifest.parent, args.manifest_root)
    rows = []
    roi_counts = Counter()
    point_counts = Counter()
    try:
        for index, record in enumerate(records):
            frame = reader.read(record)
            tensor, transform = letterbox(frame, args.locator_size)
            locator_req.infer({0: tensor}, share_inputs=True)
            if args.locator_format == "yolo":
                raw = locator_req.get_output_tensor(0).data.copy()
                boxes, classes, scores = decode_detector(raw, args.locator_confidence, args.locator_nms_iou)
                keep = classes == 0
                boxes, scores = boxes[keep], scores[keep]
            else:
                outputs = [locator_req.get_output_tensor(i).data.copy()
                           for i in range(len(locator_req.model_outputs))]
                boxes, scores, _ = decode_l192_locator(outputs, args.locator_size,
                                                       args.locator_confidence, args.locator_nms_iou)
            boxes = restore_boxes(boxes, transform, frame.shape[:2])
            order = np.argsort(-scores, kind="stable")[:16]
            boxes, scores = boxes[order], scores[order]
            roi_counts[len(boxes)] += 1

            points = []
            roi_meta = []
            dropped_rois = 0
            for crop_id, box in enumerate(boxes):
                low, high = deployed_roi(box, frame.shape[:2], args.roi_margin)
                if np.any(high <= low) or (high[0] - low[0]) < 8 or (high[1] - low[1]) < 8:
                    dropped_rois += 1
                    continue
                side_x = float(high[0] - low[0])
                side_y = float(high[1] - low[1])
                crop = crop_resize(frame, low, high, args.point_size)
                t = np.ascontiguousarray(crop[:, :, ::-1].transpose(2, 0, 1), dtype=np.float32)
                t *= np.float32(1 / 255)
                points_req.infer({0: t[None]}, share_inputs=True)
                heat = np.asarray(points_req.get_output_tensor(0).data, np.float32).reshape(
                    2, args.point_size // 2, args.point_size // 2)
                offset = np.asarray(points_req.get_output_tensor(1).data, np.float32).reshape(
                    4, args.point_size // 2, args.point_size // 2)
                decoded = decode_point_output(heat, offset, args.center_threshold, args.vertex_threshold)
                for item in decoded:
                    # The ROI is rectangular: normalized x scales by the ROI width
                    # and y by the ROI height, exactly like the deployed mapper.
                    xy = [float(low[0]) + float(item["xy_norm"][0]) * side_x,
                          float(low[1]) + float(item["xy_norm"][1]) * side_y]
                    points.append({"kind": item["kind"], "xy_full": xy,
                                   "confidence": item["confidence"], "crop_id": crop_id,
                                   "grid_xy": item["grid_xy"], "crop_low": low.tolist(),
                                   "crop_side": side_x, "crop_side_x": side_x, "crop_side_y": side_y,
                                   "crop_high": high.tolist()})
                roi_meta.append((low, high, side_x, side_y))
            merged = deduplicate_points(points, 2.0)
            point_counts[len(merged)] += 1
            metrics = score_frame(record, merged, roi_meta)
            row = {"index": index, "sample_id": record["sample_id"], "video_id": record.get("video_id"),
                   "roi_count": int(len(boxes)), "roi_dropped": int(dropped_rois),
                   "raw_point_count": len(points), "point_count": len(merged),
                   "duplicates_removed": len(points) - len(merged), "metrics": metrics}
            if args.save_per_frame:
                row["points"] = [{"kind": p["kind"], "xy_full": p["xy_full"], "confidence": p["confidence"],
                                  "crop_id": p["crop_id"], "grid_xy": p["grid_xy"]} for p in merged]
                row["gt_points"] = record.get("points", [])
                row["boxes_xyxy"] = boxes.tolist()
            rows.append(row)
            if (index + 1) % 50 == 0:
                print(json.dumps({"processed": index + 1, "total": len(records)}), flush=True)
    finally:
        reader.close()

    summary = {
        "schema": "kptr1-point-eval-v1",
        "arm": args.arm,
        "status": "COMPLETED",
        "manifest": str(args.manifest.resolve()),
        "frames": len(rows),
        "points_xml": str(args.points_xml.resolve()),
        "locator_xml": str(args.locator_xml.resolve()),
        "hashes": {"points_xml": sha256_file(args.points_xml), "locator_xml": sha256_file(args.locator_xml),
                   "manifest": sha256_file(args.manifest)},
        "decode": {"point_size": args.point_size, "center_threshold": args.center_threshold,
                   "vertex_threshold": args.vertex_threshold, "offset_format": args.offset_format,
                   "peak": "3x3 local max (cv2.dilate)", "topk_per_class": 32,
                   "dedup_radius_px": 2.0, "roi": {"style": "deployed_clip_floor_ceil",
                                                   "margin": args.roi_margin,
                                                   "crop_resize": "INTER_LINEAR square 192"},
                   "locator": {"size": args.locator_size,
                               "confidence": args.locator_confidence,
                               "nms_iou": args.locator_nms_iou, "topk": 16}},
        "metrics": aggregate(rows, "metrics"),
        "roi_count_histogram": {str(k): v for k, v in sorted(roi_counts.items())},
        "point_count_histogram": {str(k): v for k, v in sorted(point_counts.items())},
        "scope": "decoded real images, locator-predicted ROIs, all original-image GT in the denominator; "
                 "no segmentation, pose or facelet IoU",
        "facelet_acceptance": "NOT_EVALUATED_NO_PAIRED_GEOMETRY_GT",
    }
    args.output.mkdir(parents=True)
    (args.output / "rows.jsonl").write_text(
        "".join(json.dumps(r, ensure_ascii=False, allow_nan=False) + "\n" for r in rows), encoding="utf-8")
    (args.output / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in summary.items() if k != "metrics"}, ensure_ascii=False))
    for kind in ("center", "vertex", "combined"):
        m = summary["metrics"][kind]
        print(f"{kind}: gt={m['ground_truth_count']} pred={m['prediction_count']} "
              f"PCK2={m['pck_at_2px']:.4f} PCK5={m['pck_at_5px']:.4f} "
              f"FN2={m['fn_at_2px']} FP2={m['fp_at_2px']} FN20={m['fn_at_20px']} FP20={m['fp_at_20px']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
