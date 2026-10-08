#!/usr/bin/env python3
"""Analyze student failures against the human development annotations only."""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Mapping, Sequence


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import cv2  # noqa: E402
import numpy as np  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402

from core.perception.cpu_model import CubePerceptionCPU  # noqa: E402
from training.cube_perception.data import iter_jsonl  # noqa: E402
from tools.evaluate_cube_student import (  # noqa: E402
    annotation_union_roi,
    ground_truth_mask,
    load_image,
    mask_boundary,
    percentile_summary,
    sha256_file,
)


KINDS = ("vertex", "center")


def safe_ratio(numerator: float, denominator: float) -> float | None:
    return float(numerator / denominator) if denominator else None


def finite_percentiles(values: Sequence[float]) -> dict[str, float] | None:
    clean = [float(value) for value in values if value is not None and math.isfinite(value)]
    return percentile_summary(clean)


def point_arrays(record: Mapping[str, Any], row: Mapping[str, Any], kind: str):
    gt = np.asarray(
        [point["xy_original_px"] for point in record["points"] if point["kind"] == kind],
        dtype=np.float64,
    ).reshape(-1, 2)
    candidates = [candidate for candidate in row["candidates"] if candidate["kind"] == kind]
    pred = np.asarray([candidate["xy_full"] for candidate in candidates], dtype=np.float64).reshape(-1, 2)
    return gt, pred, candidates


def min_distances(left: np.ndarray, right: np.ndarray) -> list[float]:
    if not len(left):
        return []
    if not len(right):
        return [float("inf")] * len(left)
    return np.linalg.norm(left[:, None] - right[None, :], axis=2).min(axis=1).tolist()


def bbox_area_ratio(record: Mapping[str, Any]) -> float:
    boxes = [cube["bbox_xyxy"] for cube in record.get("cube_instances") or [] if cube.get("bbox_xyxy")]
    if not boxes:
        return 1.0
    array = np.asarray(boxes, dtype=np.float64)
    low = array[:, :2].min(axis=0)
    high = array[:, 2:].max(axis=0)
    return float(np.prod(np.maximum(0, high - low)) / (record["image_width"] * record["image_height"]))


def correlation(x: Sequence[float], y: Sequence[float]) -> dict[str, Any]:
    if len(x) < 3 or len(set(x)) < 2 or len(set(y)) < 2:
        return {"spearman_r": None, "p_value": None, "sample_count": len(x)}
    result = spearmanr(x, y)
    return {
        "spearman_r": float(result.statistic),
        "p_value": float(result.pvalue),
        "sample_count": len(x),
    }


def analyze_mode(
    mode_rows: Sequence[Mapping[str, Any]],
    records: Mapping[str, Mapping[str, Any]],
    *,
    match_radius: float,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    confidence: dict[str, dict[str, list[float]]] = {
        kind: defaultdict(list) for kind in KINDS
    }
    counts: dict[str, Counter] = {kind: Counter() for kind in KINDS}
    nearest_same: dict[str, list[float]] = {kind: [] for kind in KINDS}
    frame_rows = []
    per_video: dict[str, Counter] = defaultdict(Counter)
    for row in mode_rows:
        record = records[row["sample_id"]]
        human_mask = ground_truth_mask(record, (record["image_height"], record["image_width"]))
        frame_gt = frame_pred = frame_matched = frame_fp = frame_fn = frame_duplicates = 0
        frame_match_distances = []
        for kind in KINDS:
            gt, pred, candidates = point_arrays(record, row, kind)
            opposite_kind = "center" if kind == "vertex" else "vertex"
            opposite_gt, opposite_pred, _ = point_arrays(record, row, opposite_kind)
            metric = row["point_metrics"][kind]
            matched_pred = {item["prediction_index"] for item in metric["matches"]}
            unmatched_pred = set(metric["unmatched_prediction_indices"])
            duplicate_pred = set(metric["duplicate_prediction_indices"])
            matched_gt = {item["ground_truth_index"] for item in metric["matches"]}
            unmatched_gt = set(metric["unmatched_ground_truth_indices"])
            for index, candidate in enumerate(candidates):
                score = float(candidate["confidence_raw"])
                bucket = "matched" if index in matched_pred else "unmatched"
                confidence[kind][bucket].append(score)
                if index in duplicate_pred:
                    confidence[kind]["duplicate"].append(score)
            fp_inside = 0
            fp_outside = 0
            wrong_class_predictions = 0
            for index in unmatched_pred:
                x, y = pred[index]
                ix, iy = int(round(x)), int(round(y))
                inside = 0 <= ix < human_mask.shape[1] and 0 <= iy < human_mask.shape[0] and human_mask[iy, ix]
                fp_inside += int(inside)
                fp_outside += int(not inside)
                if len(opposite_gt) and float(np.linalg.norm(opposite_gt - pred[index], axis=1).min()) <= match_radius:
                    wrong_class_predictions += 1
            wrong_class_gt = 0
            for index in unmatched_gt:
                if len(opposite_pred) and float(np.linalg.norm(opposite_pred - gt[index], axis=1).min()) <= match_radius:
                    wrong_class_gt += 1
            counts[kind].update({
                "ground_truth": len(gt),
                "prediction": len(pred),
                "matched": metric["matched_count"],
                "false_positive": metric["false_positive_count"],
                "false_negative": metric["false_negative_count"],
                "duplicate": metric["duplicate_prediction_count"],
                "false_positive_inside_human_mask": fp_inside,
                "false_positive_outside_human_mask": fp_outside,
                "unmatched_prediction_near_opposite_class_gt": wrong_class_predictions,
                "unmatched_gt_near_opposite_class_prediction": wrong_class_gt,
            })
            nearest_same[kind].extend(min_distances(gt, pred))
            frame_gt += len(gt)
            frame_pred += len(pred)
            frame_matched += metric["matched_count"]
            frame_fp += metric["false_positive_count"]
            frame_fn += metric["false_negative_count"]
            frame_duplicates += metric["duplicate_prediction_count"]
            frame_match_distances.extend(item["distance_px"] for item in metric["matches"])
        mask_metric = row["mask_metrics"]
        gt_positive = mask_metric.get("ground_truth_positive_px") or 0
        pred_positive = mask_metric.get("prediction_positive_px") or 0
        item = {
            "sample_id": row["sample_id"],
            "video_id": row["video_id"],
            "bbox_area_ratio": bbox_area_ratio(record),
            "ground_truth_points": frame_gt,
            "predicted_points": frame_pred,
            "matched_points": frame_matched,
            "false_positive_points": frame_fp,
            "false_negative_points": frame_fn,
            "duplicate_points": frame_duplicates,
            "point_recall_at_20px": safe_ratio(frame_matched, frame_gt),
            "point_precision_at_20px": safe_ratio(frame_matched, frame_pred),
            "matched_epe_mean_px": float(np.mean(frame_match_distances)) if frame_match_distances else None,
            "mask_union_iou": mask_metric.get("union_iou"),
            "mask_prediction_to_gt_area_ratio": safe_ratio(pred_positive, gt_positive),
            "mask_boundary_f1": (mask_metric.get("boundary") or {}).get("f1_at_tolerance"),
            "candidate_overflow": any((row.get("overflow") or {}).values()),
        }
        frame_rows.append(item)
        per_video[str(row["video_id"])].update({
            "frames": 1,
            "ground_truth": frame_gt,
            "prediction": frame_pred,
            "matched": frame_matched,
            "false_positive": frame_fp,
            "false_negative": frame_fn,
        })

    point_summary = {}
    for kind in KINDS:
        counter = counts[kind]
        finite_nearest = [value for value in nearest_same[kind] if math.isfinite(value)]
        gt_count = counter["ground_truth"]
        pred_count = counter["prediction"]
        point_summary[kind] = {
            **dict(counter),
            "precision_at_20px": safe_ratio(counter["matched"], pred_count),
            "recall_at_20px": safe_ratio(counter["matched"], gt_count),
            "confidence": {
                bucket: finite_percentiles(values)
                for bucket, values in sorted(confidence[kind].items())
            },
            "nearest_same_class_prediction_px": finite_percentiles(finite_nearest),
            "gt_with_same_class_prediction_within": {
                f"{threshold}px": safe_ratio(sum(value <= threshold for value in nearest_same[kind]), gt_count)
                for threshold in (20, 40, 80)
            },
        }
    area = [row["bbox_area_ratio"] for row in frame_rows]
    recall = [row["point_recall_at_20px"] or 0 for row in frame_rows]
    mask_iou = [row["mask_union_iou"] or 0 for row in frame_rows]
    area_ratio = [row["mask_prediction_to_gt_area_ratio"] or 0 for row in frame_rows]
    mode_summary = {
        "points": point_summary,
        "frames_with_more_predictions_than_gt": sum(
            row["predicted_points"] > row["ground_truth_points"] for row in frame_rows
        ),
        "frames_with_fewer_predictions_than_gt": sum(
            row["predicted_points"] < row["ground_truth_points"] for row in frame_rows
        ),
        "candidate_overflow_frames": sum(row["candidate_overflow"] for row in frame_rows),
        "bbox_area_ratio": finite_percentiles(area),
        "point_recall_by_frame": finite_percentiles(recall),
        "mask_iou_by_frame": finite_percentiles(mask_iou),
        "mask_prediction_to_gt_area_ratio": finite_percentiles(area_ratio),
        "correlations": {
            "bbox_area_vs_point_recall": correlation(area, recall),
            "bbox_area_vs_mask_iou": correlation(area, mask_iou),
            "mask_area_ratio_vs_iou": correlation(area_ratio, mask_iou),
        },
        "per_video": {
            video: {
                **dict(counter),
                "precision_at_20px": safe_ratio(counter["matched"], counter["prediction"]),
                "recall_at_20px": safe_ratio(counter["matched"], counter["ground_truth"]),
            }
            for video, counter in sorted(per_video.items())
        },
        "worst_point_recall_frames": sorted(
            frame_rows, key=lambda row: (row["point_recall_at_20px"], row["sample_id"])
        )[:10],
        "worst_mask_iou_frames": sorted(
            frame_rows, key=lambda row: (row["mask_union_iou"], row["sample_id"])
        )[:10],
        "best_joint_frames": sorted(
            frame_rows,
            key=lambda row: (-(row["point_recall_at_20px"] or 0) - (row["mask_union_iou"] or 0), row["sample_id"]),
        )[:10],
    }
    return mode_summary, frame_rows


def draw_overlay(
    image: np.ndarray,
    gt_mask: np.ndarray,
    pred_probability: np.ndarray,
    record: Mapping[str, Any],
    candidates: Sequence[Mapping[str, Any]],
    *,
    title: str,
    mask_threshold: float,
) -> np.ndarray:
    pred_mask = np.nan_to_num(pred_probability, nan=0.0) >= mask_threshold
    canvas = image.copy()
    false_positive = pred_mask & ~gt_mask
    false_negative = gt_mask & ~pred_mask
    true_positive = pred_mask & gt_mask
    tint = canvas.astype(np.float32)
    for region, color in (
        (true_positive, (30, 180, 30)),
        (false_positive, (20, 20, 230)),
        (false_negative, (230, 70, 20)),
    ):
        tint[region] = tint[region] * 0.55 + np.asarray(color) * 0.45
    canvas = np.clip(tint, 0, 255).astype(np.uint8)
    gt_boundary = mask_boundary(gt_mask)
    pred_boundary = mask_boundary(pred_mask)
    canvas[gt_boundary] = (0, 255, 0)
    canvas[pred_boundary] = (255, 0, 255)
    for point in record["points"]:
        x, y = np.rint(point["xy_original_px"]).astype(int)
        color = (0, 255, 0) if point["kind"] == "vertex" else (255, 255, 0)
        cv2.circle(canvas, (x, y), 7, color, 2, cv2.LINE_AA)
    for point in candidates:
        x, y = np.rint(point["xy_full"]).astype(int)
        color = (0, 0, 255) if point["kind"] == "vertex" else (0, 165, 255)
        cv2.drawMarker(canvas, (x, y), color, cv2.MARKER_TILTED_CROSS, 12, 2, cv2.LINE_AA)
    cv2.rectangle(canvas, (0, 0), (canvas.shape[1], 34), (0, 0, 0), -1)
    cv2.putText(canvas, title, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2, cv2.LINE_AA)
    target_width = 640
    scale = target_width / canvas.shape[1]
    return cv2.resize(canvas, (target_width, round(canvas.shape[0] * scale)), interpolation=cv2.INTER_AREA)


def create_overlays(
    selected_ids: Sequence[str],
    records: Mapping[str, Mapping[str, Any]],
    model_manifest: Path,
    result_summary: Mapping[str, Any],
    output: Path,
) -> list[dict[str, Any]]:
    settings = result_summary["settings"]
    descriptor = result_summary["model"]
    model = CubePerceptionCPU(
        model_manifest,
        backend=descriptor["backend"],
        threads=int(descriptor["threads"]),
        threshold=float(settings["point_threshold"]),
    )
    output.mkdir(parents=True, exist_ok=True)
    products = []
    contact_rows = []
    for frame_id, sample_id in enumerate(selected_ids):
        record = records[sample_id]
        image = load_image(record)
        gt_mask = ground_truth_mask(record, image.shape[:2])
        roi, _ = annotation_union_roi(
            record, margin_fraction=float(settings["annotation_roi_margin_fraction"])
        )
        panels = []
        metadata = {"sample_id": sample_id, "modes": {}}
        for mode, requested_roi in (("full_image", None), ("annotation_roi", roi)):
            result = model.infer(
                image,
                frame_id=frame_id,
                timestamp_s=float(record.get("timestamp_sec") or 0),
                roi_xyxy=requested_roi,
                materialize_mask=True,
            )
            probability = result["full_mask_probability"]
            pred_mask = np.nan_to_num(probability, nan=0.0) >= float(settings["mask_threshold"])
            intersection = int(np.count_nonzero(pred_mask & gt_mask))
            union = int(np.count_nonzero(pred_mask | gt_mask))
            iou = intersection / union if union else 1.0
            title = f"{sample_id} {mode} pred={len(result['candidates'])} maskIoU={iou:.3f}"
            panels.append(draw_overlay(
                image,
                gt_mask,
                probability,
                record,
                result["candidates"],
                title=title,
                mask_threshold=float(settings["mask_threshold"]),
            ))
            metadata["modes"][mode] = {"candidate_count": len(result["candidates"]), "mask_iou": iou}
        height = min(panel.shape[0] for panel in panels)
        panels = [panel[:height] for panel in panels]
        combined = np.concatenate(panels, axis=1)
        path = output / f"{sample_id}.jpg"
        if not cv2.imwrite(str(path), combined, [cv2.IMWRITE_JPEG_QUALITY, 92]):
            raise RuntimeError(f"failed to write {path}")
        metadata["path"] = str(path.resolve())
        metadata["sha256"] = sha256_file(path)
        products.append(metadata)
        contact_rows.append(combined)
    if contact_rows:
        width = max(row.shape[1] for row in contact_rows)
        contact_rows = [cv2.copyMakeBorder(row, 0, 0, 0, width - row.shape[1], cv2.BORDER_CONSTANT) for row in contact_rows]
        contact = np.concatenate(contact_rows, axis=0)
        contact_path = output / "contact_sheet.jpg"
        cv2.imwrite(str(contact_path), contact, [cv2.IMWRITE_JPEG_QUALITY, 90])
    return products


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evaluation-manifest", type=Path, required=True)
    parser.add_argument("--evaluation-result", type=Path, required=True)
    parser.add_argument("--model-manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--overlay-count", type=int, default=6)
    args = parser.parse_args()
    if args.output.exists() and any(args.output.iterdir()):
        parser.error("output must be absent or empty")
    records_list = list(iter_jsonl(args.evaluation_manifest))
    records = {record["sample_id"]: record for record in records_list}
    rows = list(iter_jsonl(args.evaluation_result / "per_frame.jsonl"))
    result_summary = json.loads((args.evaluation_result / "summary.json").read_text(encoding="utf-8"))
    if result_summary["teacher_comparison_performed"] or result_summary["facelet_gt_used"]:
        raise ValueError("failure analysis accepts only human point/whole-mask development results")
    if result_summary["evaluation_manifest_sha256"] != sha256_file(args.evaluation_manifest):
        raise ValueError("evaluation result and manifest SHA-256 differ")
    if result_summary["model"]["model_manifest_sha256"] != sha256_file(args.model_manifest):
        raise ValueError("evaluation result and model SHA-256 differ")
    modes = {}
    frame_details = {}
    for mode in ("full_image", "annotation_roi"):
        selected = [row for row in rows if row["mode"] == mode]
        modes[mode], frame_details[mode] = analyze_mode(
            selected,
            records,
            match_radius=float(result_summary["settings"]["match_radius_px"]),
        )
    full_by_id = {row["sample_id"]: row for row in frame_details["full_image"]}
    roi_by_id = {row["sample_id"]: row for row in frame_details["annotation_roi"]}
    paired = []
    for sample_id in sorted(full_by_id):
        full, roi = full_by_id[sample_id], roi_by_id[sample_id]
        paired.append({
            "sample_id": sample_id,
            "video_id": full["video_id"],
            "point_recall_gain_roi_minus_full": roi["point_recall_at_20px"] - full["point_recall_at_20px"],
            "point_precision_gain_roi_minus_full": roi["point_precision_at_20px"] - full["point_precision_at_20px"],
            "mask_iou_gain_roi_minus_full": roi["mask_union_iou"] - full["mask_union_iou"],
        })
    analysis = {
        "kind": "HUMAN_GT_DEVELOPMENT_FAILURE_ANALYSIS_NOT_ACCEPTANCE",
        "evaluation_manifest_sha256": sha256_file(args.evaluation_manifest),
        "evaluation_result_summary_sha256": sha256_file(args.evaluation_result / "summary.json"),
        "model_manifest_sha256": sha256_file(args.model_manifest),
        "record_count": len(records),
        "teacher_output_used_as_gt": False,
        "facelet_gt_available": False,
        "modes": modes,
        "paired_roi_gain": {
            "point_recall": finite_percentiles([row["point_recall_gain_roi_minus_full"] for row in paired]),
            "point_precision": finite_percentiles([row["point_precision_gain_roi_minus_full"] for row in paired]),
            "mask_iou": finite_percentiles([row["mask_iou_gain_roi_minus_full"] for row in paired]),
        },
    }
    ranked_ids = []
    for key in ("worst_point_recall_frames", "worst_mask_iou_frames", "best_joint_frames"):
        for row in modes["annotation_roi"][key]:
            if row["sample_id"] not in ranked_ids:
                ranked_ids.append(row["sample_id"])
            if len(ranked_ids) >= args.overlay_count:
                break
        if len(ranked_ids) >= args.overlay_count:
            break
    args.output.mkdir(parents=True, exist_ok=True)
    overlay_products = create_overlays(
        ranked_ids,
        records,
        args.model_manifest,
        result_summary,
        args.output / "overlays",
    )
    analysis["diagnostic_overlays"] = overlay_products
    (args.output / "analysis.json").write_text(
        json.dumps(analysis, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(analysis, ensure_ascii=False, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
