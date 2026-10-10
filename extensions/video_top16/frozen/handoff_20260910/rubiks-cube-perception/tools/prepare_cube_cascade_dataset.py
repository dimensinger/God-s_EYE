#!/usr/bin/env python3
"""Freeze real-image locator and per-instance ROI point/segmentation datasets.

Images are decoded at their original resolution, cropped once, and stored as
lossless PNGs. The trainer subsequently letterboxes the crops to 256 pixels.
This first training set uses manual boxes with deterministic perturbations;
it is explicitly not a predicted-locator or blind end-to-end evaluation set.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import sys
from typing import Any
import zipfile

import cv2
import numpy as np

if str(Path(__file__).resolve().parents[1]) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools.prepare_yolo11n_seg_roi_grouped_dataset import (
    freeze_artifact_manifest, human_polygons, load_manifest,
    polygons_from_yolo_bytes, polygons_to_yolo_bytes, rasterize_polygons,
    sha256_file, write_json,
)

SCHEMA = "cube-cascade-dataset-v1"
EXPECTED_COUNTS = {"train": 2195, "development": 412}
MASK_ARCHIVE = "/home/AI_code/GodsEye_v1/real_A+B标注完毕(1).zip"
MASK_ARCHIVE_SHA256 = "468f8fc3ba5bce0a823df306d51b56845e5d0843f3024fa8ad56320e13048805"


class UnsafeCrop(ValueError):
    """An explicit, counted exclusion, rather than silent partial supervision."""


def validate_records(records: list[dict], expected_counts=None) -> dict:
    counts = Counter(row.get("split") for row in records)
    if expected_counts is not None and counts != Counter(expected_counts):
        raise ValueError(f"unexpected source split counts: {dict(counts)}")
    groups = {"train": set(), "development": set()}
    ids, hashes = set(), set()
    for row in records:
        sid = str(row.get("sample_id", ""))
        if not re.fullmatch(r"[A-Za-z0-9_-]+", sid) or sid in ids:
            raise ValueError(f"unsafe or repeated sample ID: {sid}")
        ids.add(sid)
        split = row.get("split")
        if split not in groups or row.get("video_id") in (None, ""):
            raise ValueError(f"{sid}: missing video ID or unsupported split")
        groups[split].add(str(row["video_id"]))
        if row.get("supervision_quality") != "raw_manual_labelme_point":
            raise ValueError(f"{sid}: only original manual real-image points are accepted")
        source = row.get("image", {})
        image_hash = source.get("sha256", "")
        if not re.fullmatch(r"[0-9a-f]{64}", image_hash) or image_hash in hashes:
            raise ValueError(f"{sid}: missing or duplicate original image SHA")
        hashes.add(image_hash)
        human_polygons(row)
        w, h = int(row["image_width"]), int(row["image_height"])
        if min(w, h) <= 0:
            raise ValueError(f"{sid}: invalid image dimensions")
        for point in row.get("points", []):
            xy = np.asarray(point.get("xy_original_px"), dtype=float)
            if point.get("kind") not in ("center", "vertex") or xy.shape != (2,) or not np.isfinite(xy).all():
                raise ValueError(f"{sid}: invalid point")
            if not (0 <= xy[0] < w and 0 <= xy[1] < h):
                raise ValueError(f"{sid}: original point lies outside image")
    overlap = groups["train"] & groups["development"]
    if overlap:
        raise ValueError(f"video leakage: {sorted(overlap)}")
    return {"counts": dict(counts), "split_groups": {key: sorted(value) for key, value in groups.items()}}


def instance_boxes(row: dict) -> list[tuple[int, np.ndarray]]:
    """Each manual instance remains separate; no all-cube box union."""
    result = []
    w, h = int(row["image_width"]), int(row["image_height"])
    for index, instance in enumerate(row.get("cube_instances", [])):
        box = np.asarray(instance.get("bbox_xyxy"), dtype=float)
        if box.shape != (4,) or not np.isfinite(box).all():
            raise ValueError(f"{row['sample_id']}: invalid cube rectangle")
        box = np.array([min(box[0], box[2]), min(box[1], box[3]), max(box[0], box[2]), max(box[1], box[3])])
        box = np.clip(box, [0, 0, 0, 0], [w, h, w, h])
        if box[2] <= box[0] or box[3] <= box[1]:
            raise ValueError(f"{row['sample_id']}: empty clipped cube rectangle")
        result.append((index, box))
    return result


def integer_crop(box, image_hw, margin=0.25) -> tuple[int, int, int, int]:
    h, w = image_hw
    x0, y0, x1, y1 = map(float, box)
    dx, dy = (x1 - x0) * margin, (y1 - y0) * margin
    crop = (max(0, math.floor(x0 - dx)), max(0, math.floor(y0 - dy)),
            min(w, math.ceil(x1 + dx)), min(h, math.ceil(y1 + dy)))
    if crop[2] <= crop[0] or crop[3] <= crop[1]:
        raise ValueError("empty crop")
    return crop


def crop_variants(box, image_hw, seed, sample_id, instance_index, jitter_count):
    clean = integer_crop(box, image_hw)
    yield "clean", clean, {"translation_fraction": [0.0, 0.0], "scale_xy": [1.0, 1.0]}
    key = f"{seed}:{sample_id}:{instance_index}".encode("utf-8")
    rng = np.random.default_rng(int.from_bytes(hashlib.sha256(key).digest()[:8], "little"))
    seen = {clean}
    box = np.asarray(box, dtype=float)
    extent, center = box[2:] - box[:2], (box[:2] + box[2:]) / 2
    for variant in range(jitter_count):
        for _ in range(128):
            translation = rng.uniform(-0.10, 0.10, 2)
            scale = np.exp(rng.uniform(-0.12, 0.12, 2))
            shifted = center + translation * extent
            half = extent * scale / 2
            crop = integer_crop(np.concatenate([shifted - half, shifted + half]), image_hw)
            if crop not in seen:
                seen.add(crop)
                yield f"jitter{variant + 1:02d}", crop, {"translation_fraction": translation.tolist(), "scale_xy": scale.tolist()}
                break
        else:
            yield f"jitter{variant + 1:02d}", None, {"skip_reason": "no_distinct_integer_crop_after_128_attempts"}


def source_polygon_rasters(row):
    hw = int(row["image_height"]), int(row["image_width"])
    scale = np.array([hw[1], hw[0]], dtype=float)
    return [(np.rint(polygon * scale), rasterize_polygons([polygon], hw)) for polygon in human_polygons(row)]


def crop_targets(row, crop, source_polygons=None, point_box_px=6.0):
    """Return exact mask raster and point centers for all objects in the crop.

    Polygons cut by a crop are excluded as a whole crop. This conservative
    version does not claim general polygon clipping, and counts each exclusion.
    It therefore cannot silently fill holes, convexify concavities, or omit a
    partly visible neighbouring cube from negative supervision.
    """
    x0, y0, x1, y1 = crop
    cw, ch = x1 - x0, y1 - y0
    source_polygons = source_polygons if source_polygons is not None else source_polygon_rasters(row)
    normalized, reference = [], np.zeros((ch, cw), np.uint8)
    for pixels, full_mask in source_polygons:
        clipped = full_mask[y0:y1, x0:x1]
        if not clipped.any():
            continue
        if not ((pixels >= [x0, y0]).all() and (pixels <= [x1, y1]).all()):
            raise UnsafeCrop("polygon_intersects_crop_boundary")
        normalized.append((pixels - [x0, y0]) / [cw, ch])
        reference |= clipped
    if not normalized:
        raise UnsafeCrop("no_visible_mask_in_crop")
    if any(len(polygon) > 1000 for polygon in normalized):
        raise UnsafeCrop("polygon_exceeds_1000_vertices")
    segmentation = polygons_to_yolo_bytes(normalized)
    roundtrip = rasterize_polygons(polygons_from_yolo_bytes(segmentation), (ch, cw))
    difference = int(np.count_nonzero(reference != roundtrip))
    if difference:
        raise UnsafeCrop("mask_roundtrip_changed_pixels")
    lines, selected = [], []
    desired_side = float(point_box_px) * max(cw, ch) / 256.0
    if not (0 < point_box_px <= 32):
        raise ValueError("point_box_px must be in (0,32]")
    for point_index, point in enumerate(row.get("points", [])):
        x, y = map(float, point["xy_original_px"])
        if not (x0 <= x < x1 and y0 <= y < y1):
            continue
        local_x, local_y = x - x0, y - y0
        bw = min(desired_side, 2 * local_x, 2 * (cw - local_x))
        bh = min(desired_side, 2 * local_y, 2 * (ch - local_y))
        if min(bw, bh) <= 1e-8:
            raise UnsafeCrop("point_center_on_crop_boundary")
        cls = {"center": 0, "vertex": 1}[point["kind"]]
        lines.append(f"{cls} {local_x / cw:.17g} {local_y / ch:.17g} {bw / cw:.17g} {bh / ch:.17g}")
        selected.append(point_index)
    points = (("\n".join(lines) + "\n") if lines else "").encode("utf-8")
    return {"point_labels": points, "segmentation_labels": segmentation,
            "point_indices": selected, "polygon_count": len(normalized),
            "positive_mask_pixels": int(reference.sum()), "mask_roundtrip_difference_px": difference}


def _link(source: Path, target: Path):
    target.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.link(source, target)
    except OSError:
        shutil.copyfile(source, target)


def build_dataset(records, source_manifest: Path, output: Path, seed=20260911, point_box_px=6.0, expected_counts=None):
    audit = validate_records(records, expected_counts)
    output = output.resolve()
    if output.exists():
        raise ValueError(f"output must not exist: {output}")
    temporary = output.with_name(output.name + f".building-{os.getpid()}")
    temporary.mkdir(parents=True, exist_ok=False)
    lists = {stage: {split: [] for split in ("train", "development", "development_perturbed")} for stage in ("locator", "points", "segmentation")}
    provenance, evaluation, exclusions, stats, zip_cache = [], [], [], Counter(), {}
    try:
        for row in records:
            sid, split = str(row["sample_id"]), str(row["split"])
            source = row["image"]
            archive_path = str(source["zip_path"])
            if archive_path not in zip_cache:
                zip_cache[archive_path] = zipfile.ZipFile(archive_path)
            raw = zip_cache[archive_path].read(source["member"])
            if hashlib.sha256(raw).hexdigest() != source["sha256"]:
                raise ValueError(f"{sid}: original encoded image SHA mismatch")
            image = cv2.imdecode(np.frombuffer(raw, dtype=np.uint8), cv2.IMREAD_COLOR)
            hw = int(row["image_height"]), int(row["image_width"])
            if image is None or image.shape[:2] != hw:
                raise ValueError(f"{sid}: image decode or dimension mismatch")
            boxes = instance_boxes(row)
            suffix = Path(source["member"]).suffix.lower()
            if suffix not in (".jpg", ".jpeg", ".png"):
                raise ValueError(f"{sid}: unsupported image suffix")
            relative = Path("locator", "images", split, sid + suffix)
            path = temporary / relative
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(raw)
            label_path = temporary / "locator" / "labels" / split / (sid + ".txt")
            label_path.parent.mkdir(parents=True, exist_ok=True)
            labels = []
            for _, box in boxes:
                cx, cy = (box[:2] + box[2:]) / 2
                bw, bh = box[2:] - box[:2]
                labels.append(f"0 {cx / hw[1]:.17g} {cy / hw[0]:.17g} {bw / hw[1]:.17g} {bh / hw[0]:.17g}")
            # Missing rectangle is unknown supervision, never a negative image.
            label_path.write_text("\n".join(labels) + ("\n" if labels else ""), encoding="utf-8")
            if boxes:
                lists["locator"][split].append(relative)
                stats[f"locator_{split}_images"] += 1
                stats[f"locator_{split}_boxes"] += len(boxes)
            else:
                exclusions.append({"sample_id": sid, "stage": "locator", "reason": "no_manual_cube_rectangle", "split": split})
            base = {"sample_id": sid, "split": split, "video_id": str(row["video_id"]), "source_image": source,
                    "teacher_exposure": row.get("teacher_exposure"), "blind_eligible": False}
            provenance.append({**base, "stage": "locator", "image": relative.as_posix(), "included": bool(boxes), "box_count": len(boxes)})
            evaluation.append({**base, "full_image": relative.as_posix(), "cube_instances": row.get("cube_instances", []),
                               "points": row.get("points", []), "mask": row["mask"], "locator_label_available": bool(boxes)})
            rasters = source_polygon_rasters(row)
            for instance_index, box in boxes:
                for variant, crop, perturbation in crop_variants(box, hw, seed, sid, instance_index, 2 if split == "train" else 1):
                    subset = split if split == "train" or variant == "clean" else "development_perturbed"
                    info = {**base, "instance_index": instance_index, "variant": variant, "crop_xyxy": crop,
                            "manual_box_xyxy": box.tolist(), "perturbation": perturbation, "subset": subset}
                    if crop is None:
                        exclusions.append({**info, "stage": "roi", "reason": perturbation["skip_reason"]})
                        continue
                    try:
                        targets = crop_targets(row, crop, rasters, point_box_px)
                    except UnsafeCrop as error:
                        exclusions.append({**info, "stage": "roi", "reason": str(error)})
                        continue
                    name = f"{sid}_i{instance_index:02d}_{variant}"
                    x0, y0, x1, y1 = crop
                    ok, encoded = cv2.imencode(".png", image[y0:y1, x0:x1], [cv2.IMWRITE_PNG_COMPRESSION, 3])
                    if not ok:
                        raise ValueError(f"{sid}: PNG encode failed")
                    point_relative = Path("points", "images", subset, name + ".png")
                    point_path = temporary / point_relative
                    point_path.parent.mkdir(parents=True, exist_ok=True)
                    point_path.write_bytes(encoded.tobytes())
                    for stage, data in (("points", targets["point_labels"]), ("segmentation", targets["segmentation_labels"])):
                        image_relative = Path(stage, "images", subset, name + ".png")
                        if stage != "points":
                            _link(point_path, temporary / image_relative)
                        label = temporary / stage / "labels" / subset / (name + ".txt")
                        label.parent.mkdir(parents=True, exist_ok=True)
                        label.write_bytes(data)
                        lists[stage][subset].append(image_relative)
                        stats[f"{stage}_{subset}_images"] += 1
                    provenance.append({**info, "stage": "roi", "image": point_relative.as_posix(),
                                       "original_crop_width": x1 - x0, "original_crop_height": y1 - y0,
                                       **{key: value for key, value in targets.items() if not key.endswith("labels")}})
            stats[f"source_{split}_images"] += 1
    finally:
        for archive in zip_cache.values():
            archive.close()
    stages = {}
    for stage, subsets in lists.items():
        names = {0: "center", 1: "vertex"} if stage == "points" else {0: "cube"}
        for subset, paths in subsets.items():
            destination = temporary / stage / (subset + ".txt")
            destination.parent.mkdir(parents=True, exist_ok=True)
            # Absolute final paths avoid Ultralytics' list-relative './' rule.
            destination.write_text("".join(str(output / path).replace("\\", "/") + "\n" for path in paths), encoding="utf-8")
        stages[stage] = {"names": names, "imgsz": 320 if stage == "locator" else 256,
                         "train": f"{stage}/train.txt", "val": f"{stage}/development.txt",
                         "development_perturbed": f"{stage}/development_perturbed.txt",
                         "counts": {key: len(value) for key, value in subsets.items()}}
        for extra in ("", "_perturbed") if stage != "locator" else ("",):
            val = "development_perturbed" if extra else "development"
            content = f"path: {json.dumps(str(output), ensure_ascii=True)}\ntrain: {stage}/train.txt\nval: {stage}/{val}.txt\nnames:\n"
            content += "".join(f"  {key}: {value}\n" for key, value in names.items())
            (temporary / f"{stage}{extra}.yaml").write_text(content, encoding="utf-8")
    for filename, values in (("sample_provenance.jsonl", provenance), ("evaluation_sources.jsonl", evaluation), ("exclusions.jsonl", exclusions)):
        with (temporary / filename).open("w", encoding="utf-8", newline="\n") as stream:
            for value in values:
                stream.write(json.dumps(value, ensure_ascii=False, allow_nan=False) + "\n")
    manifest = {"schema": SCHEMA, "source_manifest_sha256": sha256_file(source_manifest), "seed": seed,
                "stages": stages, "split_groups": audit["split_groups"], "counts": dict(stats),
                "source_counts": audit["counts"], "exclusion_counts": dict(Counter(item["reason"] for item in exclusions)),
                "mask_authoritative_archive": {"path": MASK_ARCHIVE, "sha256": MASK_ARCHIVE_SHA256,
                    "identity_basis": "prior byte-for-byte archive audit; embedded manifest polygons used without rereading archive"},
                "crop_policy": {"margin_per_side": 0.25, "per_instance": True, "native_resolution_png": True,
                    "train_views": ["clean", "jitter01", "jitter02"], "development_views": ["clean", "jitter01"],
                    "jitter_translation_fraction": 0.10, "jitter_log_scale_limit": 0.12,
                    "distinct_integer_crops_required": True, "partial_polygon_policy": "exclude_entire_roi_and_record_reason",
                    "all_points_and_complete_polygons_in_crop_included": True, "point_box_px_at_256": point_box_px},
                "evaluation_contract": {"source_rows_preserved": len(evaluation), "development_source_rows": audit["counts"].get("development", 0),
                    "roi_metrics_conditional_on_exclusions": True, "full_source_evaluation_manifest": "evaluation_sources.jsonl",
                    "accepted_roi_unique_source_counts": {
                        subset: len({item["sample_id"] for item in provenance if item["stage"] == "roi" and item["subset"] == subset})
                        for subset in ("train", "development", "development_perturbed")},
                    "development_sources_without_clean_roi": sorted(
                        {item["sample_id"] for item in evaluation if item["split"] == "development"}
                        - {item["sample_id"] for item in provenance if item["stage"] == "roi" and item["subset"] == "development"}),
                    "predicted_locator_crops": False, "independent_real_facelet_gt": False,
                    "development_is_blind": False, "synthetic_images": 0},
                "training_started": False}
    write_json(temporary / "dataset_manifest.json", manifest)
    artifact = freeze_artifact_manifest(temporary)
    artifact["schema"] = "cube-cascade-artifact-manifest-v1"
    write_json(temporary / "artifact_manifest.json", artifact)
    temporary.rename(output)
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=20260911)
    parser.add_argument("--point-box-px", type=float, default=6.0)
    parser.add_argument("--max-samples", type=int)
    args = parser.parse_args()
    records = load_manifest(args.manifest)
    validate_records(records, EXPECTED_COUNTS)
    if args.max_samples is not None:
        if args.max_samples <= 0:
            parser.error("--max-samples must be positive")
        records = records[:args.max_samples]
    result = build_dataset(records, args.manifest, args.output, args.seed, args.point_box_px,
                           EXPECTED_COUNTS if args.max_samples is None else None)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
