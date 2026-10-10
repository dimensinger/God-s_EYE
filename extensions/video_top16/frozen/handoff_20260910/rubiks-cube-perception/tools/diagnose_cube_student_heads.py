#!/usr/bin/env python3
"""Inspect trained H/O heads against human point annotations.

This is a development diagnostic, not an acceptance evaluator.  It reads the
PyTorch checkpoint so it can inspect logits that are intentionally absent from
the online candidate API.  The fixed online threshold is only *measured* here;
the script does not tune or change it.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import json
import os
from pathlib import Path
import random
import sys
from typing import Any, Mapping, Sequence
import zipfile


REPO_ROOT = Path(os.environ.get("CUBE_REPO_ROOT", Path(__file__).resolve().parents[1])).resolve()
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

from core.perception.roi import make_roi_transform  # noqa: E402
from training.cube_perception.model import SmallCubePerception  # noqa: E402


SCHEMA = "cube-student-head-diagnostic-v1"
KINDS = ("vertex", "center")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_records(path: Path) -> list[dict[str, Any]]:
    text = path.read_text(encoding="utf-8")
    if text.lstrip().startswith("["):
        value = json.loads(text)
    else:
        value = [json.loads(line) for line in text.splitlines() if line.strip()]
    if not isinstance(value, list):
        raise ValueError("manifest must contain a JSON array or JSONL records")
    return value


def select_video_stratified(
    records: Sequence[dict[str, Any]], maximum: int | None, seed: int
) -> list[dict[str, Any]]:
    ordered = sorted(
        records,
        key=lambda row: (
            str(row.get("video_id", "unknown")),
            int(row.get("frame_idx") or -1),
            str(row.get("sample_id")),
        ),
    )
    if maximum is None or len(ordered) <= maximum:
        return ordered
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in ordered:
        groups[str(row.get("video_id", "unknown"))].append(row)
    rng = random.Random(seed)
    for rows in groups.values():
        rng.shuffle(rows)
    keys = sorted(groups)
    rng.shuffle(keys)
    chosen: list[dict[str, Any]] = []
    depth = 0
    while len(chosen) < maximum:
        added = False
        for key in keys:
            if depth < len(groups[key]):
                chosen.append(groups[key][depth])
                added = True
                if len(chosen) == maximum:
                    break
        if not added:
            break
        depth += 1
    return sorted(chosen, key=lambda row: str(row.get("sample_id")))


class ImageReader:
    def __init__(self) -> None:
        self.archives: dict[str, zipfile.ZipFile] = {}

    def close(self) -> None:
        for archive in self.archives.values():
            archive.close()

    def read(self, record: Mapping[str, Any]) -> np.ndarray:
        info = record.get("image") or record.get("source_image") or {}
        local = info.get("local_path")
        if local and Path(local).is_file():
            image = cv2.imread(str(local), cv2.IMREAD_COLOR)
        elif info.get("storage") == "remote_zip" or (info.get("zip_path") and info.get("member")):
            path = str(info["zip_path"])
            if path not in self.archives:
                self.archives[path] = zipfile.ZipFile(path)
            raw = self.archives[path].read(str(info["member"]))
            image = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
        else:
            path = info.get("path")
            image = cv2.imread(str(path), cv2.IMREAD_COLOR) if path else None
        if image is None:
            raise RuntimeError(f"cannot decode {record.get('sample_id')}: {info}")
        expected = (int(record["image_height"]), int(record["image_width"]))
        if image.shape[:2] != expected:
            raise ValueError(f"{record.get('sample_id')}: image dimensions {image.shape[:2]} != {expected}")
        return image


def annotation_union_roi(record: Mapping[str, Any], margin: float = 0.25):
    boxes = [item.get("bbox_xyxy") for item in record.get("cube_instances", [])]
    boxes = [box for box in boxes if box is not None and len(box) == 4]
    if not boxes:
        return None
    values = np.asarray(boxes, dtype=np.float64)
    x0, y0 = values[:, :2].min(axis=0)
    x1, y1 = values[:, 2:].max(axis=0)
    mx, my = (x1 - x0) * margin, (y1 - y0) * margin
    return float(x0 - mx), float(y0 - my), float(x1 + mx), float(y1 + my)


def local_maxima(probability: np.ndarray) -> list[tuple[float, int, int]]:
    peaks = probability == cv2.dilate(probability, np.ones((3, 3), np.uint8))
    count, components = cv2.connectedComponents(peaks.astype(np.uint8), connectivity=8)
    result: list[tuple[float, int, int]] = []
    for component in range(1, count):
        ys, xs = np.where(components == component)
        order = np.lexsort((xs, ys, -probability[ys, xs]))
        index = int(order[0])
        result.append((float(probability[ys[index], xs[index]]), int(ys[index]), int(xs[index])))
    return sorted(result, key=lambda item: (-item[0], item[1], item[2]))


def distribution(values: Sequence[float]) -> dict[str, float] | None:
    if not values:
        return None
    array = np.asarray(values, dtype=np.float64)
    return {
        "count": int(len(array)),
        "mean": float(array.mean()),
        "p10": float(np.percentile(array, 10)),
        "p50": float(np.percentile(array, 50)),
        "p90": float(np.percentile(array, 90)),
        "p95": float(np.percentile(array, 95)),
        "p99": float(np.percentile(array, 99)),
        "max": float(array.max()),
    }


def fraction(flags: Sequence[bool]) -> float | None:
    return float(np.mean(np.asarray(flags, dtype=np.float64))) if flags else None


def summarize_mode(rows: Sequence[Mapping[str, Any]], threshold: float) -> dict[str, Any]:
    result: dict[str, Any] = {
        "frame_count": len(rows),
        "fixed_online_threshold_measured_only": threshold,
        "by_kind": {},
    }
    for kind in KINDS:
        points = [point for row in rows for point in row["points"] if point["kind"] == kind]
        frames = [row["classes"][kind] for row in rows]
        near_confidence = [value for frame in frames for value in frame["near_gt_peak_confidences"]]
        far_confidence = [value for frame in frames for value in frame["far_peak_confidences"]]
        result["by_kind"][kind] = {
            "ground_truth_count_in_crop": len(points),
            "gt_exact_cell_probability": distribution([p["exact_probability"] for p in points]),
            "gt_local_3x3_max_probability": distribution([p["local_3x3_max_probability"] for p in points]),
            "gt_exact_probability_at_or_above_fixed_threshold_fraction": fraction(
                [p["exact_probability"] >= threshold for p in points]
            ),
            "gt_local_3x3_at_or_above_fixed_threshold_fraction": fraction(
                [p["local_3x3_max_probability"] >= threshold for p in points]
            ),
            "gt_exact_cell_is_local_max_fraction": fraction([p["exact_cell_is_local_max"] for p in points]),
            "nearest_unthresholded_peak_distance_px": distribution(
                [p["nearest_peak_distance_px"] for p in points]
            ),
            "nearest_fixed_threshold_peak_distance_px": distribution(
                [p["nearest_threshold_peak_distance_px"] for p in points if p["nearest_threshold_peak_distance_px"] is not None]
            ),
            "gt_with_unthresholded_peak_within_5px_fraction": fraction(
                [p["nearest_peak_distance_px"] <= 5 for p in points]
            ),
            "gt_with_unthresholded_peak_within_20px_fraction": fraction(
                [p["nearest_peak_distance_px"] <= 20 for p in points]
            ),
            "gt_with_fixed_threshold_peak_within_20px_fraction": fraction(
                [p["nearest_threshold_peak_distance_px"] is not None and p["nearest_threshold_peak_distance_px"] <= 20 for p in points]
            ),
            "offset_error_if_gt_cell_selected_full_px": distribution(
                [p["offset_error_at_gt_cell_full_px"] for p in points]
            ),
            "decoded_gt_cell_error_full_px": distribution(
                [p["decoded_gt_cell_error_full_px"] for p in points]
            ),
            "peak_count": int(sum(frame["peak_count"] for frame in frames)),
            "peaks_at_or_above_fixed_threshold": int(sum(frame["threshold_peak_count"] for frame in frames)),
            "threshold_peaks_within_20px_of_gt": int(sum(frame["near_gt_peak_count"] for frame in frames)),
            "threshold_peaks_farther_than_20px_from_gt": int(sum(frame["far_peak_count"] for frame in frames)),
            "near_gt_threshold_peak_confidence": distribution(near_confidence),
            "far_from_gt_threshold_peak_confidence": distribution(far_confidence),
            "global_argmax_distance_to_nearest_gt_px": distribution(
                [frame["global_argmax_distance_to_nearest_gt_px"] for frame in frames if frame["global_argmax_distance_to_nearest_gt_px"] is not None]
            ),
            "background_probability": distribution(
                [value for frame in frames for value in frame["background_probability_sample"]]
            ),
        }
    return result


def inspect_mode(
    model: SmallCubePerception,
    device: torch.device,
    records: Sequence[dict[str, Any]],
    images: ImageReader,
    size: int,
    mode: str,
    threshold: float,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    frames: list[dict[str, Any]] = []
    point_rows: list[dict[str, Any]] = []
    for frame_index, record in enumerate(records):
        image = images.read(record)
        roi = None if mode == "full_image" else annotation_union_roi(record)
        transform = make_roi_transform(image.shape[:2], (size, size), roi)
        prepared = transform.prepare(image)
        tensor = torch.from_numpy(prepared[None]).to(device)
        with torch.inference_mode():
            heat_logits, offsets, _ = model(tensor)
        probability = heat_logits[0].sigmoid().detach().cpu().numpy()
        offset = offsets[0].detach().cpu().numpy()
        x0, y0, x1, y1 = transform.crop_xyxy
        points_by_kind: dict[str, list[dict[str, Any]]] = {kind: [] for kind in KINDS}
        for point in record.get("points", []):
            x, y = map(float, point["xy_original_px"])
            if x0 <= x < x1 and y0 <= y < y1:
                points_by_kind[point["kind"]].append(point)
        frame_result: dict[str, Any] = {
            "sample_id": str(record.get("sample_id")),
            "video_id": str(record.get("video_id", "unknown")),
            "frame_idx": record.get("frame_idx"),
            "mode": mode,
            "transform": transform.to_dict(),
            "classes": {},
            "points": [],
        }
        for label, kind in enumerate(KINDS):
            peaks = local_maxima(probability[label])
            peak_full: list[tuple[float, np.ndarray]] = []
            for confidence, py, px in peaks:
                input_xy = 2 * (np.array([px, py], np.float64) + offset[2 * label:2 * label + 2, py, px])
                peak_full.append((confidence, transform.map_points(input_xy, inverse=True)))
            gt_full = np.asarray(
                [point["xy_original_px"] for point in points_by_kind[kind]], dtype=np.float64
            ).reshape(-1, 2)
            threshold_peaks = [(score, xy) for score, xy in peak_full if score >= threshold]
            near_confidence: list[float] = []
            far_confidence: list[float] = []
            for score, xy in threshold_peaks:
                nearest = float(np.linalg.norm(gt_full - xy, axis=1).min()) if len(gt_full) else float("inf")
                (near_confidence if nearest <= 20 else far_confidence).append(score)
            global_distance = None
            if peak_full and len(gt_full):
                global_distance = float(np.linalg.norm(gt_full - peak_full[0][1], axis=1).min())
            # Sample genuine background cells deterministically, excluding a 3-cell
            # radius around every GT target cell.  This is descriptive only.
            background = np.ones(probability[label].shape, dtype=bool)
            yy, xx = np.mgrid[:background.shape[0], :background.shape[1]]
            for point in points_by_kind[kind]:
                input_xy = transform.map_points(point["xy_original_px"])
                gx, gy = np.floor(input_xy / 2).astype(int)
                background[(xx - gx) ** 2 + (yy - gy) ** 2 <= 9] = False
            background_values = probability[label][background]
            if len(background_values) > 512:
                positions = np.linspace(0, len(background_values) - 1, 512, dtype=int)
                background_values = background_values[positions]
            frame_result["classes"][kind] = {
                "gt_count_in_crop": len(gt_full),
                "peak_count": len(peaks),
                "threshold_peak_count": len(threshold_peaks),
                "near_gt_peak_count": len(near_confidence),
                "far_peak_count": len(far_confidence),
                "near_gt_peak_confidences": near_confidence,
                "far_peak_confidences": far_confidence,
                "global_argmax_confidence": float(peak_full[0][0]) if peak_full else None,
                "global_argmax_distance_to_nearest_gt_px": global_distance,
                "background_probability_sample": background_values.astype(float).tolist(),
            }
            maxima_mask = probability[label] == cv2.dilate(probability[label], np.ones((3, 3), np.uint8))
            for point_index, point in enumerate(points_by_kind[kind]):
                full_xy = np.asarray(point["xy_original_px"], dtype=np.float64)
                input_xy = transform.map_points(full_xy)
                head_xy = input_xy / 2
                gx, gy = np.floor(head_xy).astype(int)
                if not (0 <= gx < probability.shape[2] and 0 <= gy < probability.shape[1]):
                    raise RuntimeError(f"{record.get('sample_id')}: included GT mapped outside head")
                sy0, sy1 = max(0, gy - 1), min(probability.shape[1], gy + 2)
                sx0, sx1 = max(0, gx - 1), min(probability.shape[2], gx + 2)
                nearest_peak = min(
                    (float(np.linalg.norm(xy - full_xy)), score) for score, xy in peak_full
                ) if peak_full else (float("inf"), None)
                nearest_threshold = min(
                    (float(np.linalg.norm(xy - full_xy)), score) for score, xy in threshold_peaks
                ) if threshold_peaks else (None, None)
                predicted_fraction = offset[2 * label:2 * label + 2, gy, gx].astype(np.float64)
                target_fraction = head_xy - [gx, gy]
                offset_input_error = 2 * (predicted_fraction - target_fraction)
                zero = transform.map_points([0.0, 0.0], inverse=True)
                delta = transform.map_points(offset_input_error, inverse=True) - zero
                decoded_full = transform.map_points(2 * (np.array([gx, gy]) + predicted_fraction), inverse=True)
                row = {
                    "sample_id": str(record.get("sample_id")),
                    "video_id": str(record.get("video_id", "unknown")),
                    "mode": mode,
                    "kind": kind,
                    "point_index_within_kind": point_index,
                    "xy_original_px": full_xy.tolist(),
                    "head_cell_xy": [int(gx), int(gy)],
                    "target_fractional_offset": target_fraction.tolist(),
                    "predicted_fractional_offset_at_gt_cell": predicted_fraction.tolist(),
                    "exact_probability": float(probability[label, gy, gx]),
                    "local_3x3_max_probability": float(probability[label, sy0:sy1, sx0:sx1].max()),
                    "exact_cell_is_local_max": bool(maxima_mask[gy, gx]),
                    "nearest_peak_distance_px": nearest_peak[0],
                    "nearest_peak_confidence": nearest_peak[1],
                    "nearest_threshold_peak_distance_px": nearest_threshold[0],
                    "nearest_threshold_peak_confidence": nearest_threshold[1],
                    "offset_error_at_gt_cell_full_px": float(np.linalg.norm(delta)),
                    "decoded_gt_cell_error_full_px": float(np.linalg.norm(decoded_full - full_xy)),
                }
                frame_result["points"].append(row)
                point_rows.append(row)
        frames.append(frame_result)
    return frames, point_rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--split", choices=("train", "development"), required=True)
    parser.add_argument("--max-samples", type=int)
    parser.add_argument("--seed", type=int, default=20260911)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--fixed-threshold", type=float, default=0.2)
    parser.add_argument("--modes", nargs="+", choices=("full_image", "annotation_roi"), default=("full_image", "annotation_roi"))
    args = parser.parse_args()
    if args.output.exists():
        parser.error("output directory already exists")
    if args.max_samples is not None and args.max_samples < 1:
        parser.error("max-samples must be positive")
    if not 0 < args.fixed_threshold < 1:
        parser.error("fixed-threshold must be in (0,1)")
    records = [row for row in load_records(args.manifest) if row.get("split") == args.split]
    if not records:
        parser.error(f"manifest has no {args.split} records")
    records = select_video_stratified(records, args.max_samples, args.seed)
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    size = int(checkpoint["size"])
    backbone = str(checkpoint["backbone"])
    model = SmallCubePerception(backbone)
    model.load_state_dict(checkpoint["model"], strict=True)
    device = torch.device(args.device)
    model.to(device).eval()
    args.output.mkdir(parents=True)
    reader = ImageReader()
    all_frames: list[dict[str, Any]] = []
    all_points: list[dict[str, Any]] = []
    summaries: dict[str, Any] = {}
    try:
        for mode in args.modes:
            frames, points = inspect_mode(
                model, device, records, reader, size, mode, args.fixed_threshold
            )
            all_frames.extend(frames)
            all_points.extend(points)
            summaries[mode] = summarize_mode(frames, args.fixed_threshold)
    finally:
        reader.close()
    per_frame = args.output / "per_frame.jsonl"
    per_point = args.output / "per_point.jsonl"
    with per_frame.open("w", encoding="utf-8") as stream:
        for row in all_frames:
            stream.write(json.dumps(row, separators=(",", ":"), allow_nan=False) + "\n")
    with per_point.open("w", encoding="utf-8") as stream:
        for row in all_points:
            stream.write(json.dumps(row, separators=(",", ":"), allow_nan=False) + "\n")
    summary = {
        "schema": SCHEMA,
        "purpose": "human-GT head diagnosis; not threshold tuning or acceptance",
        "split": args.split,
        "sample_count": len(records),
        "sample_selection": "all" if args.max_samples is None else "deterministic_video_stratified",
        "selection_seed": args.seed,
        "sample_ids": [str(row.get("sample_id")) for row in records],
        "video_counts": dict(sorted(__import__("collections").Counter(str(row.get("video_id", "unknown")) for row in records).items())),
        "manifest": str(args.manifest.resolve()),
        "manifest_sha256": sha256_file(args.manifest),
        "checkpoint": str(args.checkpoint.resolve()),
        "checkpoint_sha256": sha256_file(args.checkpoint),
        "checkpoint_epoch": int(checkpoint.get("epoch", -1)),
        "backbone": backbone,
        "input_size": size,
        "device": str(device),
        "fixed_online_threshold_measured_only": args.fixed_threshold,
        "modes": summaries,
        "limitations": [
            "uses training/development human point labels, not independent blind or facelet GT",
            "annotation_roi uses human cube rectangles and is not autonomous inference",
            "background samples exclude three head cells around GT but remain descriptive, not calibrated negatives",
            "no threshold or model parameter is changed",
        ],
    }
    summary_path = args.output / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, allow_nan=False), encoding="utf-8")
    artifact = {
        "schema": "artifact-manifest-v1",
        "files": [
            {"path": path.name, "sha256": sha256_file(path), "bytes": path.stat().st_size}
            for path in (summary_path, per_frame, per_point)
        ],
    }
    (args.output / "artifact_manifest.json").write_text(
        json.dumps(artifact, indent=2, allow_nan=False), encoding="utf-8"
    )
    print(json.dumps({"output": str(args.output.resolve()), "sample_count": len(records), "modes": list(summaries)}, indent=2))


if __name__ == "__main__":
    main()
