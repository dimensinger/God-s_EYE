#!/usr/bin/env python3
"""Evaluate the shared-head student on development-only human annotations.

This tool measures unordered vertex/center localization and whole-cube mask
quality in original-image coordinates.  It never invokes a legacy teacher and
does not evaluate per-facelet IoU, pose correctness, or an independent blind
test.  ``annotation_roi`` uses human cube rectangles and is reported separately
from autonomous full-image inference.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
from collections import Counter, defaultdict
from pathlib import Path
from time import perf_counter
from typing import Any, Iterable, Mapping, Sequence


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import cv2  # noqa: E402
import numpy as np  # noqa: E402
from scipy.optimize import linear_sum_assignment  # noqa: E402

from core.perception.cpu_model import MaskObservation  # noqa: E402
from core.perception.heatmap_decode import decode_heatmaps  # noqa: E402
from core.perception.roi import make_roi_transform  # noqa: E402
from training.cube_perception.data import iter_jsonl  # noqa: E402


DEFAULT_EVALUATION_MANIFEST = REPO_ROOT / "external" / "evaluation_dev" / "evaluation_manifest.jsonl"
SCHEMA_VERSION = "cube-student-development-evaluation-v1"
KINDS = ("vertex", "center")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def percentile_summary(values: Sequence[float]) -> dict[str, float] | None:
    if not values:
        return None
    array = np.asarray(values, dtype=np.float64)
    return {
        "mean": float(array.mean()),
        "p50": float(np.percentile(array, 50)),
        "p95": float(np.percentile(array, 95)),
        "max": float(array.max()),
    }


def dummy_match_points(
    ground_truth: Sequence[Sequence[float]],
    predictions: Sequence[Sequence[float]],
    *,
    radius_px: float,
    pck_thresholds_px: Sequence[float],
) -> dict[str, Any]:
    """Globally match points one-to-one, with explicit miss/false-positive dummies."""
    gt = np.asarray(ground_truth, dtype=np.float64).reshape(-1, 2)
    pred = np.asarray(predictions, dtype=np.float64).reshape(-1, 2)
    if radius_px <= 0 or not np.isfinite(radius_px):
        raise ValueError("radius_px must be finite and positive")
    thresholds = tuple(float(value) for value in pck_thresholds_px)
    if not thresholds or min(thresholds) <= 0 or max(thresholds) > radius_px:
        raise ValueError("PCK thresholds must be positive and no larger than the dummy radius")
    if not np.isfinite(gt).all() or not np.isfinite(pred).all():
        raise ValueError("point arrays must be finite")
    n_gt, n_pred = len(gt), len(pred)
    distance = np.linalg.norm(gt[:, None, :] - pred[None, :, :], axis=2)
    matched: list[dict[str, Any]] = []
    matched_gt: set[int] = set()
    matched_pred: set[int] = set()
    if n_gt and n_pred:
        size = n_gt + n_pred
        impossible = max(1e9, radius_px * 1e6)
        cost = np.full((size, size), impossible, dtype=np.float64)
        cost[:n_gt, :n_pred] = np.where(distance <= radius_px, distance, impossible)
        dummy_cost = radius_px / 2.0 + np.finfo(np.float64).eps * max(1.0, radius_px) * 8
        for index in range(n_gt):
            cost[index, n_pred + index] = dummy_cost
        for index in range(n_pred):
            cost[n_gt + index, index] = dummy_cost
        cost[n_gt:, n_pred:] = 0.0
        rows, columns = linear_sum_assignment(cost)
        for row, column in zip(rows.tolist(), columns.tolist()):
            if row < n_gt and column < n_pred and distance[row, column] <= radius_px:
                matched_gt.add(row)
                matched_pred.add(column)
                matched.append({
                    "ground_truth_index": row,
                    "prediction_index": column,
                    "distance_px": float(distance[row, column]),
                })
    unmatched_gt = sorted(set(range(n_gt)) - matched_gt)
    unmatched_pred = sorted(set(range(n_pred)) - matched_pred)
    duplicate_predictions = [
        index for index in unmatched_pred
        if n_gt and float(distance[:, index].min()) <= radius_px
    ]
    distances = [item["distance_px"] for item in matched]
    pck = {
        f"pck_at_{threshold:g}px": (
            sum(value <= threshold for value in distances) / n_gt if n_gt else None
        )
        for threshold in thresholds
    }
    return {
        "ground_truth_count": n_gt,
        "prediction_count": n_pred,
        "matched_count": len(matched),
        "false_negative_count": len(unmatched_gt),
        "false_positive_count": len(unmatched_pred),
        "duplicate_prediction_count": len(duplicate_predictions),
        "matches": matched,
        "unmatched_ground_truth_indices": unmatched_gt,
        "unmatched_prediction_indices": unmatched_pred,
        "duplicate_prediction_indices": duplicate_predictions,
        "matched_epe_px": percentile_summary(distances),
        "pck_denominator": "all human GT points; unmatched GT counts incorrect",
        **pck,
    }


def mask_boundary(mask: np.ndarray) -> np.ndarray:
    mask = np.asarray(mask, dtype=bool)
    if mask.ndim != 2:
        raise ValueError("mask must be 2D")
    if not mask.any():
        return np.zeros_like(mask)
    eroded = cv2.erode(mask.astype(np.uint8), np.ones((3, 3), np.uint8), iterations=1)
    return mask & ~eroded.astype(bool)


def mask_metrics(
    prediction: np.ndarray | None,
    ground_truth: np.ndarray,
    *,
    boundary_tolerance_px: float,
) -> dict[str, Any]:
    gt = np.asarray(ground_truth, dtype=bool)
    if prediction is None:
        return {
            "status": "UNAVAILABLE_UNTRAINED_OR_UNMATERIALIZED_MASK_HEAD",
            "intersection_px": None,
            "union_px": None,
            "union_iou": None,
            "boundary": None,
        }
    pred = np.asarray(prediction, dtype=bool)
    if pred.shape != gt.shape:
        raise ValueError(f"mask shape mismatch: prediction={pred.shape}, GT={gt.shape}")
    intersection = int(np.count_nonzero(pred & gt))
    union = int(np.count_nonzero(pred | gt))
    iou = float(intersection / union) if union else 1.0
    pred_boundary = mask_boundary(pred)
    gt_boundary = mask_boundary(gt)
    pred_count, gt_count = int(pred_boundary.sum()), int(gt_boundary.sum())
    boundary: dict[str, Any]
    if not pred_count and not gt_count:
        boundary = {
            "status": "BOTH_EMPTY",
            "prediction_boundary_px": 0,
            "ground_truth_boundary_px": 0,
            "precision_at_tolerance": 1.0,
            "recall_at_tolerance": 1.0,
            "f1_at_tolerance": 1.0,
            "assd_px": 0.0,
            "symmetric_distance_p95_px": 0.0,
        }
    elif not pred_count or not gt_count:
        boundary = {
            "status": "ONE_EMPTY",
            "prediction_boundary_px": pred_count,
            "ground_truth_boundary_px": gt_count,
            "precision_at_tolerance": 0.0 if pred_count else None,
            "recall_at_tolerance": 0.0 if gt_count else None,
            "f1_at_tolerance": 0.0,
            "assd_px": None,
            "symmetric_distance_p95_px": None,
        }
    else:
        distance_to_gt = cv2.distanceTransform((~gt_boundary).astype(np.uint8), cv2.DIST_L2, 5)
        distance_to_pred = cv2.distanceTransform((~pred_boundary).astype(np.uint8), cv2.DIST_L2, 5)
        pred_distances = distance_to_gt[pred_boundary].astype(np.float64)
        gt_distances = distance_to_pred[gt_boundary].astype(np.float64)
        precision = float(np.mean(pred_distances <= boundary_tolerance_px))
        recall = float(np.mean(gt_distances <= boundary_tolerance_px))
        f1 = float(2 * precision * recall / (precision + recall)) if precision + recall else 0.0
        symmetric = np.concatenate((pred_distances, gt_distances))
        boundary = {
            "status": "OK",
            "prediction_boundary_px": pred_count,
            "ground_truth_boundary_px": gt_count,
            "tolerance_px": boundary_tolerance_px,
            "precision_at_tolerance": precision,
            "recall_at_tolerance": recall,
            "f1_at_tolerance": f1,
            "assd_px": float((pred_distances.mean() + gt_distances.mean()) / 2),
            "symmetric_distance_p95_px": float(np.percentile(symmetric, 95)),
        }
    return {
        "status": "OK",
        "prediction_positive_px": int(pred.sum()),
        "ground_truth_positive_px": int(gt.sum()),
        "intersection_px": intersection,
        "union_px": union,
        "union_iou": iou,
        "boundary": boundary,
    }


def ground_truth_mask(record: Mapping[str, Any], hw: tuple[int, int]) -> np.ndarray:
    mask_info = record.get("mask") or {}
    if not mask_info.get("available"):
        raise ValueError(f"{record.get('sample_id')}: human mask GT is unavailable")
    height, width = hw
    scale = np.array([width, height], dtype=np.float64)
    result = np.zeros((height, width), dtype=np.uint8)
    for polygon in mask_info.get("polygons_xy_normalized") or []:
        points = np.asarray(polygon, dtype=np.float64)
        if points.ndim != 2 or points.shape[1] != 2 or len(points) < 3 or not np.isfinite(points).all():
            raise ValueError(f"{record.get('sample_id')}: invalid mask polygon")
        vertices = np.rint(np.clip(points, 0, 1) * scale).astype(np.int32)
        vertices[:, 0] = np.clip(vertices[:, 0], 0, width - 1)
        vertices[:, 1] = np.clip(vertices[:, 1], 0, height - 1)
        cv2.fillPoly(result, [vertices], 1)
    return result.astype(bool)


def annotation_union_roi(
    record: Mapping[str, Any], *, margin_fraction: float
) -> tuple[tuple[float, float, float, float] | None, str]:
    boxes = [cube.get("bbox_xyxy") for cube in record.get("cube_instances") or []]
    boxes = [box for box in boxes if box is not None and len(box) == 4]
    if not boxes:
        return None, "MISSING_ANNOTATION_BBOX_FALLBACK_FULL"
    array = np.asarray(boxes, dtype=np.float64)
    x0, y0 = array[:, :2].min(axis=0)
    x1, y1 = array[:, 2:].max(axis=0)
    margin_x, margin_y = (x1 - x0) * margin_fraction, (y1 - y0) * margin_fraction
    return (float(x0 - margin_x), float(y0 - margin_y), float(x1 + margin_x), float(y1 + margin_y)), "HUMAN_ANNOTATION_UNION_ROI"


class OracleHeadContract:
    """Encode human GT into the actual H/O/M head geometry and decode it back."""

    def __init__(self, size: int = 192, threshold: float = 0.2) -> None:
        if size not in (160, 192, 256):
            raise ValueError("oracle size must match a supported student input")
        self.size = size
        self.threshold = threshold
        self.mask_trained = True

    def infer(
        self,
        image: np.ndarray,
        *,
        frame_id: int,
        timestamp_s: float,
        roi_xyxy: Sequence[float] | None,
        ground_truth_points: Sequence[Mapping[str, Any]],
        ground_truth_mask_full: np.ndarray,
    ) -> dict[str, Any]:
        start = perf_counter()
        transform = make_roi_transform(image.shape[:2], (self.size, self.size), roi_xyxy)
        side = self.size // 2
        heatmap = np.full((2, side, side), -20.0, dtype=np.float32)
        offset = np.zeros((4, side, side), dtype=np.float32)
        occupied: dict[tuple[int, int, int], int] = {}
        collisions = []
        outside = []
        x0, y0, x1, y1 = transform.crop_xyxy
        for point_index, point in enumerate(ground_truth_points):
            x, y = map(float, point["xy_original_px"])
            if not (x0 <= x < x1 and y0 <= y < y1):
                outside.append(point_index)
                continue
            label = {"vertex": 0, "center": 1}[point["kind"]]
            input_xy = transform.map_points([x, y])
            gx, gy = np.floor(input_xy / 2).astype(int)
            if not (0 <= gx < side and 0 <= gy < side):
                outside.append(point_index)
                continue
            key = (label, int(gy), int(gx))
            if key in occupied:
                collisions.append([occupied[key], point_index])
                continue
            occupied[key] = point_index
            heatmap[label, gy, gx] = 20.0
            offset[2 * label:2 * label + 2, gy, gx] = input_xy / 2 - [gx, gy]
        decoded = decode_heatmaps(
            heatmap, offset, transform, threshold=self.threshold, frame_id=frame_id
        )

        input_mask = np.zeros((self.size, self.size), dtype=np.float32)
        rh, rw = transform.resized_hw
        px, py = transform.pad_xy
        crop = ground_truth_mask_full[y0:y1, x0:x1].astype(np.float32)
        input_mask[py:py + rh, px:px + rw] = cv2.resize(crop, (rw, rh), interpolation=cv2.INTER_AREA)
        head_probability = cv2.resize(input_mask, (side, side), interpolation=cv2.INTER_AREA)
        observation = MaskObservation(
            head_probability.astype(np.float32), transform, int(frame_id), float(timestamp_s), True
        )
        done = perf_counter()
        return {
            **decoded,
            "frame_id": int(frame_id),
            "timestamp_s": float(timestamp_s),
            "mask": observation,
            "full_mask_probability": observation.full_probability(),
            "transform": transform.to_dict(),
            "backend": "oracle_head_contract",
            "device": "CPU",
            "quality_status": "ORACLE_HEAD_CONTRACT_NOT_MODEL_ACCURACY",
            "timing_ms": {"preprocess": 0.0, "network": 0.0, "decode_and_mask": (done - start) * 1000, "fresh_total": (done - start) * 1000},
            "oracle_representation_collisions": collisions,
            "oracle_points_outside_roi": outside,
        }


def load_image(record: Mapping[str, Any]) -> np.ndarray:
    info = record.get("image") or {}
    path = info.get("local_path") or info.get("path")
    if not path:
        raise ValueError(f"{record.get('sample_id')}: evaluation image is not materialized")
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise RuntimeError(f"cannot decode {path}")
    expected = (int(record["image_height"]), int(record["image_width"]))
    if image.shape[:2] != expected:
        raise ValueError(f"{record.get('sample_id')}: image dimensions changed: {image.shape[:2]} != {expected}")
    expected_sha = info.get("sha256")
    if expected_sha and sha256_file(Path(path)) != expected_sha:
        raise ValueError(f"{record.get('sample_id')}: image SHA-256 differs from manifest")
    return image


def validate_evaluation_records(records: Sequence[Mapping[str, Any]]) -> None:
    if not records:
        raise ValueError("evaluation manifest is empty")
    ids = [str(record.get("sample_id")) for record in records]
    if len(ids) != len(set(ids)):
        raise ValueError("evaluation manifest has duplicate sample IDs")
    for record in records:
        if record.get("split") != "development":
            raise ValueError(f"training/non-development record forbidden: {record.get('sample_id')}")
        if record.get("blind_eligible") is not False:
            raise ValueError("evaluation records must explicitly state blind_eligible=false")
        if not record.get("points"):
            raise ValueError(f"{record.get('sample_id')}: point GT missing")
        if not record.get("mask", {}).get("available"):
            raise ValueError(f"{record.get('sample_id')}: mask GT missing")


def evaluate_points_for_frame(
    ground_truth_points: Sequence[Mapping[str, Any]],
    candidates: Sequence[Mapping[str, Any]],
    *,
    match_radius_px: float,
    pck_thresholds_px: Sequence[float],
) -> dict[str, Any]:
    result = {}
    for kind in KINDS:
        gt = [point["xy_original_px"] for point in ground_truth_points if point["kind"] == kind]
        pred = [point["xy_full"] for point in candidates if point["kind"] == kind]
        result[kind] = dummy_match_points(
            gt, pred, radius_px=match_radius_px, pck_thresholds_px=pck_thresholds_px
        )
    return result


def aggregate_point_rows(
    rows: Sequence[Mapping[str, Any]], pck_thresholds_px: Sequence[float]
) -> dict[str, Any]:
    by_kind: dict[str, dict[str, Any]] = {}
    for kind in KINDS:
        metrics = [row["point_metrics"][kind] for row in rows]
        distances = [
            match["distance_px"] for metric in metrics for match in metric["matches"]
        ]
        gt_count = sum(metric["ground_truth_count"] for metric in metrics)
        by_kind[kind] = {
            "ground_truth_count": gt_count,
            "prediction_count": sum(metric["prediction_count"] for metric in metrics),
            "matched_count": sum(metric["matched_count"] for metric in metrics),
            "false_negative_count": sum(metric["false_negative_count"] for metric in metrics),
            "false_positive_count": sum(metric["false_positive_count"] for metric in metrics),
            "duplicate_prediction_count": sum(metric["duplicate_prediction_count"] for metric in metrics),
            "matched_epe_px": percentile_summary(distances),
            **{
                f"pck_at_{threshold:g}px": (
                    sum(distance <= threshold for distance in distances) / gt_count if gt_count else None
                )
                for threshold in pck_thresholds_px
            },
        }
    combined_metrics = [row["point_metrics"][kind] for row in rows for kind in KINDS]
    combined_distances = [
        match["distance_px"] for metric in combined_metrics for match in metric["matches"]
    ]
    combined_gt = sum(metric["ground_truth_count"] for metric in combined_metrics)
    combined = {
        "ground_truth_count": combined_gt,
        "prediction_count": sum(metric["prediction_count"] for metric in combined_metrics),
        "matched_count": sum(metric["matched_count"] for metric in combined_metrics),
        "false_negative_count": sum(metric["false_negative_count"] for metric in combined_metrics),
        "false_positive_count": sum(metric["false_positive_count"] for metric in combined_metrics),
        "duplicate_prediction_count": sum(metric["duplicate_prediction_count"] for metric in combined_metrics),
        "matched_epe_px": percentile_summary(combined_distances),
        **{
            f"pck_at_{threshold:g}px": (
                sum(distance <= threshold for distance in combined_distances) / combined_gt if combined_gt else None
            )
            for threshold in pck_thresholds_px
        },
    }
    return {"by_kind": by_kind, "combined": combined}


def aggregate_mask_rows(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    available = [row["mask_metrics"] for row in rows if row["mask_metrics"]["status"] == "OK"]
    if not available:
        return {"status": "UNAVAILABLE", "evaluated_frame_count": 0}
    intersections = sum(metric["intersection_px"] for metric in available)
    unions = sum(metric["union_px"] for metric in available)
    boundaries = [metric["boundary"] for metric in available]
    return {
        "status": "OK",
        "evaluated_frame_count": len(available),
        "micro_union_iou": float(intersections / unions) if unions else 1.0,
        "frame_union_iou": percentile_summary([metric["union_iou"] for metric in available]),
        "boundary_f1_at_tolerance": percentile_summary([
            boundary["f1_at_tolerance"] for boundary in boundaries
            if boundary.get("f1_at_tolerance") is not None
        ]),
        "boundary_assd_px": percentile_summary([
            boundary["assd_px"] for boundary in boundaries if boundary.get("assd_px") is not None
        ]),
        "boundary_symmetric_distance_p95_px": percentile_summary([
            boundary["symmetric_distance_p95_px"] for boundary in boundaries
            if boundary.get("symmetric_distance_p95_px") is not None
        ]),
        "empty_prediction_frame_count": sum(
            metric["prediction_positive_px"] == 0 for metric in available
        ),
    }


def model_descriptor(
    model_manifest: Path | None,
    *,
    oracle_contract: bool,
    oracle_size: int,
    backend: str,
    threads: int,
    point_threshold: float,
) -> tuple[Any, dict[str, Any]]:
    if oracle_contract:
        oracle = OracleHeadContract(oracle_size, point_threshold)
        return oracle, {
            "kind": "ORACLE_HEAD_COORDINATE_CONTRACT",
            "model_accuracy_claim": False,
            "input_size": oracle_size,
            "backend": "numpy_opencv_contract",
            "device": "CPU",
        }
    if model_manifest is None:
        raise ValueError("a student model manifest is required unless --oracle-contract is used")
    from core.perception.cpu_model import CubePerceptionCPU

    model = CubePerceptionCPU(
        model_manifest, backend=backend, threads=threads, threshold=point_threshold
    )
    return model, {
        "kind": "EXPORTED_STUDENT_CPU_FP32",
        "model_manifest": str(model_manifest.resolve()),
        "model_manifest_sha256": sha256_file(model_manifest),
        "backend": backend,
        "threads": threads,
        "device": "CPU",
        "input_size": model.size,
        "mask_trained": model.mask_trained,
    }


def run_evaluation(args: argparse.Namespace) -> dict[str, Any]:
    if args.output.exists() and any(args.output.iterdir()):
        raise FileExistsError(f"refusing to overwrite non-empty output: {args.output}")
    records = list(iter_jsonl(args.evaluation_manifest))
    validate_evaluation_records(records)
    model, descriptor = model_descriptor(
        args.model_manifest,
        oracle_contract=args.oracle_contract,
        oracle_size=args.oracle_size,
        backend=args.backend,
        threads=args.threads,
        point_threshold=args.point_threshold,
    )
    args.output.mkdir(parents=True, exist_ok=True)
    cv2.setNumThreads(1)
    rows_by_mode: dict[str, list[dict[str, Any]]] = defaultdict(list)
    all_rows = []
    # Actual backend warmups use the first development image and are excluded.
    if not args.oracle_contract:
        warm_image = load_image(records[0])
        for mode in ("full_image", "annotation_roi"):
            roi, _ = annotation_union_roi(records[0], margin_fraction=args.roi_margin)
            if mode == "full_image":
                roi = None
            model.infer(warm_image, frame_id=-1, timestamp_s=0.0, roi_xyxy=roi, materialize_mask=False)

    with (args.output / "per_frame.jsonl").open("w", encoding="utf-8", newline="\n") as stream:
        for frame_id, record in enumerate(records):
            image = load_image(record)
            gt_mask = ground_truth_mask(record, image.shape[:2])
            gt_points = record["points"]
            annotation_roi, annotation_roi_status = annotation_union_roi(
                record, margin_fraction=args.roi_margin
            )
            for mode in ("full_image", "annotation_roi"):
                roi = None if mode == "full_image" else annotation_roi
                roi_status = "FULL_IMAGE_AUTONOMOUS_INPUT" if mode == "full_image" else annotation_roi_status
                if args.oracle_contract:
                    inference = model.infer(
                        image,
                        frame_id=frame_id,
                        timestamp_s=float(record.get("timestamp_sec") or 0.0),
                        roi_xyxy=roi,
                        ground_truth_points=gt_points,
                        ground_truth_mask_full=gt_mask,
                    )
                else:
                    inference = model.infer(
                        image,
                        frame_id=frame_id,
                        timestamp_s=float(record.get("timestamp_sec") or 0.0),
                        roi_xyxy=roi,
                        materialize_mask=True,
                    )
                probability = inference.get("full_mask_probability")
                prediction_mask = None
                finite_mask_pixels = 0
                if probability is not None:
                    finite = np.isfinite(probability)
                    finite_mask_pixels = int(finite.sum())
                    if finite.any():
                        prediction_mask = np.nan_to_num(
                            probability, nan=0.0, posinf=0.0, neginf=0.0
                        ) >= args.mask_threshold
                point_result = evaluate_points_for_frame(
                    gt_points,
                    inference["candidates"],
                    match_radius_px=args.match_radius_px,
                    pck_thresholds_px=args.pck_thresholds_px,
                )
                mask_result = mask_metrics(
                    prediction_mask, gt_mask, boundary_tolerance_px=args.boundary_tolerance_px
                )
                row = {
                    "schema_version": SCHEMA_VERSION,
                    "sample_id": record["sample_id"],
                    "video_id": record["video_id"],
                    "split": "development",
                    "mode": mode,
                    "annotation_roi_is_human_oracle": mode == "annotation_roi",
                    "roi_status": roi_status,
                    "roi_xyxy_requested": roi,
                    "transform": inference["transform"],
                    "point_metrics": point_result,
                    "mask_metrics": mask_result,
                    "finite_mask_probability_px": finite_mask_pixels,
                    "candidates": inference["candidates"],
                    "overflow": inference.get("overflow"),
                    "plateau_suppressed": inference.get("plateau_suppressed"),
                    "outside_roi_rejected": inference.get("outside_roi_rejected", 0),
                    "timing_ms": inference["timing_ms"],
                    "quality_status": inference.get("quality_status"),
                    "oracle_representation_collisions": inference.get("oracle_representation_collisions", []),
                    "oracle_points_outside_roi": inference.get("oracle_points_outside_roi", []),
                    "teacher_comparison_performed": False,
                    "facelet_gt_used": False,
                }
                rows_by_mode[mode].append(row)
                all_rows.append(row)
                stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False, separators=(",", ":")) + "\n")

    modes = {}
    for mode, rows in rows_by_mode.items():
        modes[mode] = {
            "frame_count": len(rows),
            "annotation_roi_is_human_oracle": mode == "annotation_roi",
            "annotation_roi_fallback_full_count": sum(
                row["roi_status"] == "MISSING_ANNOTATION_BBOX_FALLBACK_FULL" for row in rows
            ),
            "points": aggregate_point_rows(rows, args.pck_thresholds_px),
            "mask": aggregate_mask_rows(rows),
            "fresh_total_ms": percentile_summary([
                float(row["timing_ms"]["fresh_total"]) for row in rows
            ]),
            "network_ms": percentile_summary([
                float(row["timing_ms"]["network"]) for row in rows
            ]),
            "candidate_overflow_frames": sum(
                any((row.get("overflow") or {}).values()) for row in rows
            ),
            "oracle_representation_collision_count": sum(
                len(row["oracle_representation_collisions"]) for row in rows
            ),
        }
    summary = {
        "schema_version": SCHEMA_VERSION,
        "kind": (
            "ORACLE_HEAD_CONTRACT_NOT_MODEL_ACCURACY"
            if args.oracle_contract else "STUDENT_DEVELOPMENT_DIAGNOSTIC_NOT_ACCEPTANCE"
        ),
        "evaluation_manifest": str(args.evaluation_manifest.resolve()),
        "evaluation_manifest_sha256": sha256_file(args.evaluation_manifest),
        "record_count": len(records),
        "video_group_count": len({record["video_id"] for record in records}),
        "split": "development",
        "blind_test": False,
        "teacher_comparison_performed": False,
        "facelet_gt_used": False,
        "whole_cube_mask_gt_used": True,
        "per_facelet_iou_acceptance": "NOT_EVALUATED_MISSING_INDEPENDENT_FACELET_GT",
        "model": descriptor,
        "settings": {
            "point_threshold": args.point_threshold,
            "mask_threshold": args.mask_threshold,
            "match_radius_px": args.match_radius_px,
            "pck_thresholds_px": list(args.pck_thresholds_px),
            "boundary_tolerance_px": args.boundary_tolerance_px,
            "annotation_roi_margin_fraction": args.roi_margin,
            "coordinates": "original_image_pixel_centres",
            "point_matching": "per-class one-to-one Hungarian with miss/false-positive dummies",
            "duplicate_definition": "unmatched prediction within dummy radius of any same-class GT",
            "mask_metric": "binary whole-cube union IoU plus symmetric boundary metrics",
        },
        "modes": modes,
    }
    (args.output / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    products = {
        name: {"size_bytes": path.stat().st_size, "sha256": sha256_file(path)}
        for name, path in {
            "summary.json": args.output / "summary.json",
            "per_frame.jsonl": args.output / "per_frame.jsonl",
        }.items()
    }
    (args.output / "artifact_manifest.json").write_text(
        json.dumps({"schema_version": SCHEMA_VERSION, "products": products}, indent=2) + "\n",
        encoding="utf-8",
    )
    return summary


def parse_thresholds(value: str) -> tuple[float, ...]:
    try:
        thresholds = tuple(sorted(set(float(item) for item in value.split(",") if item.strip())))
    except ValueError as exc:
        raise argparse.ArgumentTypeError("PCK thresholds must be comma-separated numbers") from exc
    if not thresholds or min(thresholds) <= 0:
        raise argparse.ArgumentTypeError("PCK thresholds must be positive")
    return thresholds


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evaluation-manifest", type=Path, default=DEFAULT_EVALUATION_MANIFEST)
    model = parser.add_mutually_exclusive_group(required=True)
    model.add_argument("--model-manifest", type=Path)
    model.add_argument("--oracle-contract", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--backend", choices=("openvino", "onnxruntime"), default="openvino")
    parser.add_argument("--threads", type=int, choices=(1, 2, 4), default=2)
    parser.add_argument("--oracle-size", type=int, choices=(160, 192, 256), default=192)
    parser.add_argument("--point-threshold", type=float, default=0.2)
    parser.add_argument("--mask-threshold", type=float, default=0.5)
    parser.add_argument("--match-radius-px", type=float, default=20.0)
    parser.add_argument("--pck-thresholds-px", type=parse_thresholds, default=parse_thresholds("2,5,10,20"))
    parser.add_argument("--boundary-tolerance-px", type=float, default=2.0)
    parser.add_argument("--roi-margin", type=float, default=0.25)
    args = parser.parse_args()
    if not 0 < args.point_threshold < 1 or not 0 < args.mask_threshold < 1:
        parser.error("point/mask thresholds must be in (0,1)")
    if args.match_radius_px <= 0 or max(args.pck_thresholds_px) > args.match_radius_px:
        parser.error("match radius must be positive and at least the largest PCK threshold")
    if args.boundary_tolerance_px < 0 or not 0 <= args.roi_margin <= 1:
        parser.error("boundary tolerance and ROI margin are out of range")
    return args


def main() -> int:
    args = parse_args()
    summary = run_evaluation(args)
    print(json.dumps(summary, ensure_ascii=False, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
