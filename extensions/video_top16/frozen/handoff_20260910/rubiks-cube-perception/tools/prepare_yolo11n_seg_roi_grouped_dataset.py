#!/usr/bin/env python3
"""Build the frozen real-mask dataset for one YOLO11n-seg ROI fine-tune.

The source is the unified, video-grouped manifest and the original encoded
image ZIP.  Every training source produces four identical 25%-context oracle
ROI views and one full-image view.  Development is materialized once as an ROI
view and once as a full-image view so the two conditions can be reported
separately.

Mask vertices are copied from the human LabelMe polygons and transformed by a
single crop translation/scale.  They are never convex-hulled, simplified, or
filled from pose.  The source and ROI labels are rasterized during the build;
an exact pixel comparison protects concave and self-intersecting occlusion
boundaries, including the tiny holes present in a few source polygons.  Each
vertex is then repeated in place to Ultralytics' 1000-point segment length, so
the trainer does not introduce its own interpolated boundary samples.
"""

from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
from typing import Any, Iterable, Mapping, Sequence
import zipfile

import cv2
import numpy as np


SCHEMA = "yolo11n-seg-roi-grouped-dataset-v1"
EXPECTED_UNIFIED_SHA256 = "f514a8712da7d8294d0b273fbcf9896f1580c2037f5d160787ad9c847d118edb"
EXPECTED_COUNTS = {"train": 2195, "development": 412}
ROI_CONTEXT_FRACTION = 0.25
TRAIN_ROI_REPEATS = 4
ULTRALYTICS_SEGMENT_POINTS = 1000
SUPPORTED_IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png"}


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_manifest(path: Path) -> list[dict[str, Any]]:
    text = path.read_text(encoding="utf-8")
    value = json.loads(text) if text.lstrip().startswith("[") else [
        json.loads(line) for line in text.splitlines() if line.strip()
    ]
    if not isinstance(value, list):
        raise ValueError("unified manifest must be a JSON array or JSONL records")
    return value


def write_json(path: Path, value: Any) -> None:
    path.write_text(
        json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def write_jsonl(path: Path, values: Iterable[Mapping[str, Any]]) -> None:
    with path.open("w", encoding="utf-8", newline="\n") as stream:
        for value in values:
            stream.write(
                json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False) + "\n"
            )


def validate_grouped_records(
    records: Sequence[Mapping[str, Any]],
    expected_counts: Mapping[str, int] = EXPECTED_COUNTS,
) -> dict[str, Any]:
    split_counts = Counter(str(record.get("split")) for record in records)
    if split_counts != Counter(expected_counts):
        raise ValueError(f"unexpected grouped split counts: {dict(split_counts)}")
    sample_ids = [str(record.get("sample_id", "")) for record in records]
    if any(not sample_id or Path(sample_id).name != sample_id for sample_id in sample_ids):
        raise ValueError("every sample_id must be a safe non-empty filename stem")
    duplicates = sorted(sample_id for sample_id, count in Counter(sample_ids).items() if count != 1)
    if duplicates:
        raise ValueError(f"duplicate sample IDs: {duplicates[:10]}")
    groups: dict[str, set[str]] = {split: set() for split in expected_counts}
    for record in records:
        video_id = record.get("video_id")
        if video_id is None or str(video_id) == "":
            raise ValueError(f"{record.get('sample_id')}: missing video_id")
        groups[str(record["split"])].add(str(video_id))
    overlap = sorted(groups["train"] & groups["development"])
    if overlap:
        raise ValueError(f"video leakage between train and development: {overlap}")
    return {
        "sample_counts": dict(sorted(split_counts.items())),
        "video_counts": {split: len(groups[split]) for split in sorted(groups)},
        "video_overlap": overlap,
    }


def human_polygons(record: Mapping[str, Any]) -> list[np.ndarray]:
    sample_id = str(record.get("sample_id"))
    mask = record.get("mask") or {}
    if not mask.get("available"):
        raise ValueError(f"{sample_id}: an explicit human mask is required")
    if mask.get("annotation_source") != "human_labelme_polygon":
        raise ValueError(f"{sample_id}: non-human mask supervision is not allowed")
    if mask.get("provenance_class") != "known_human":
        raise ValueError(f"{sample_id}: mask provenance must be known_human")
    if float(mask.get("supervision_weight", 0.0)) != 1.0:
        raise ValueError(f"{sample_id}: this comparison requires weight-1 human masks")
    image_sha = (record.get("source_image") or record.get("image") or {}).get("sha256")
    if mask.get("image_sha256") and image_sha and mask["image_sha256"] != image_sha:
        raise ValueError(f"{sample_id}: mask/image identity SHA mismatch")
    values = mask.get("polygons_xy_normalized")
    if not isinstance(values, list) or not values:
        raise ValueError(f"{sample_id}: missing polygons_xy_normalized")
    polygons: list[np.ndarray] = []
    for polygon_index, value in enumerate(values):
        polygon = np.asarray(value, dtype=np.float64)
        if polygon.ndim != 2 or polygon.shape[1] != 2 or len(polygon) < 3:
            raise ValueError(f"{sample_id}: polygon {polygon_index} must be Nx2 with N >= 3")
        if not np.isfinite(polygon).all():
            raise ValueError(f"{sample_id}: polygon {polygon_index} contains a non-finite coordinate")
        if float(polygon.min()) < 0.0 or float(polygon.max()) > 1.0:
            raise ValueError(f"{sample_id}: polygon {polygon_index} is outside [0,1]")
        if len(np.unique(polygon, axis=0)) < 3:
            raise ValueError(f"{sample_id}: polygon {polygon_index} has fewer than three unique vertices")
        polygons.append(polygon)
    return polygons


def polygon_is_concave(polygon: np.ndarray) -> bool:
    signs: list[bool] = []
    for index in range(len(polygon)):
        a, b, c = polygon[index - 1], polygon[index], polygon[(index + 1) % len(polygon)]
        first, second = b - a, c - b
        cross = float(first[0] * second[1] - first[1] * second[0])
        if abs(cross) > 1e-12:
            signs.append(cross > 0)
    return bool(signs and any(sign != signs[0] for sign in signs))


def rasterize_polygons(polygons: Sequence[np.ndarray], image_hw: tuple[int, int]) -> np.ndarray:
    height, width = map(int, image_hw)
    if height <= 0 or width <= 0:
        raise ValueError(f"invalid image size: {image_hw}")
    mask = np.zeros((height, width), dtype=np.uint8)
    scale = np.array([width, height], dtype=np.float64)
    for polygon in polygons:
        vertices = np.rint(np.asarray(polygon, dtype=np.float64) * scale).astype(np.int32)
        cv2.fillPoly(mask, [vertices], color=1)
    return mask


def mask_topology(mask: np.ndarray) -> dict[str, int]:
    components, _ = cv2.connectedComponents(mask, connectivity=8)
    contours, hierarchy = cv2.findContours(mask, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    hole_count = 0
    hole_area_px = 0.0
    if hierarchy is not None:
        for index, item in enumerate(hierarchy[0]):
            if int(item[3]) >= 0:
                hole_count += 1
                hole_area_px += abs(float(cv2.contourArea(contours[index])))
    return {
        "positive_pixels": int(mask.sum()),
        "connected_components": max(0, int(components) - 1),
        "hole_count": hole_count,
        "hole_contour_area_px": int(round(hole_area_px)),
    }


def derive_oracle_roi(
    record: Mapping[str, Any],
    polygons: Sequence[np.ndarray],
    context_fraction: float = ROI_CONTEXT_FRACTION,
) -> tuple[int, int, int, int, str]:
    """Return an integer crop containing all human-positive mask vertices.

    Cube rectangles seed the ROI when available.  The visible-mask envelope is
    always unioned before adding context because the supervision contract is
    all visible cubes; five records in the frozen set contain human-positive
    pixels outside the cube rectangle.  The one record without a usable cube
    rectangle falls back explicitly to the human mask envelope.
    """

    height, width = int(record["image_height"]), int(record["image_width"])
    if min(height, width) <= 0:
        raise ValueError(f"{record.get('sample_id')}: invalid image dimensions")
    boxes: list[tuple[float, float, float, float]] = []
    for box_record in record.get("cube_instances") or []:
        value = box_record.get("bbox_xyxy")
        if value is None or len(value) != 4 or not np.isfinite(np.asarray(value, dtype=float)).all():
            continue
        xa, ya, xb, yb = map(float, value)
        x0, x1 = sorted((xa, xb))
        y0, y1 = sorted((ya, yb))
        if x1 > x0 and y1 > y0:
            boxes.append((x0, y0, x1, y1))
    pixel_polygons = [polygon * np.array([width, height], dtype=np.float64) for polygon in polygons]
    mask_x0 = min(float(polygon[:, 0].min()) for polygon in pixel_polygons)
    mask_y0 = min(float(polygon[:, 1].min()) for polygon in pixel_polygons)
    mask_x1 = max(float(polygon[:, 0].max()) for polygon in pixel_polygons)
    mask_y1 = max(float(polygon[:, 1].max()) for polygon in pixel_polygons)
    if boxes:
        base_x0 = min(mask_x0, *(box[0] for box in boxes))
        base_y0 = min(mask_y0, *(box[1] for box in boxes))
        base_x1 = max(mask_x1, *(box[2] for box in boxes))
        base_y1 = max(mask_y1, *(box[3] for box in boxes))
        basis = "cube_boxes_union_visible_human_mask"
    else:
        base_x0, base_y0, base_x1, base_y1 = mask_x0, mask_y0, mask_x1, mask_y1
        basis = "visible_human_mask_fallback_no_cube_box"
    extent_w, extent_h = base_x1 - base_x0, base_y1 - base_y0
    if extent_w <= 0 or extent_h <= 0:
        raise ValueError(f"{record.get('sample_id')}: degenerate ROI envelope")
    margin_x, margin_y = extent_w * context_fraction, extent_h * context_fraction
    crop_x0 = max(0, int(math.floor(base_x0 - margin_x)))
    crop_y0 = max(0, int(math.floor(base_y0 - margin_y)))
    crop_x1 = min(width, int(math.ceil(base_x1 + margin_x)))
    crop_y1 = min(height, int(math.ceil(base_y1 + margin_y)))
    if crop_x1 <= crop_x0 or crop_y1 <= crop_y0:
        raise ValueError(f"{record.get('sample_id')}: empty ROI after clipping")
    return crop_x0, crop_y0, crop_x1, crop_y1, basis


def transform_polygons_to_roi(
    polygons: Sequence[np.ndarray],
    full_hw: tuple[int, int],
    crop_xyxy: tuple[int, int, int, int],
) -> list[np.ndarray]:
    height, width = map(int, full_hw)
    x0, y0, x1, y1 = map(int, crop_xyxy)
    crop_w, crop_h = x1 - x0, y1 - y0
    transformed: list[np.ndarray] = []
    for polygon in polygons:
        # The training target is the documented pixel raster of the human
        # polygon.  Quantize once in full-image coordinates, then translate the
        # same integer vertices into the crop.  Transforming normalized floats
        # first can move exact half-pixel vertices under binary rounding and did
        # change 55 boundary pixels in real sample 003356.
        pixels = np.rint(
            np.asarray(polygon, dtype=np.float64) * np.array([width, height], dtype=np.float64)
        )
        value = (pixels - np.array([x0, y0], dtype=np.float64)) / np.array([crop_w, crop_h])
        if float(value.min()) < -1e-10 or float(value.max()) > 1.0 + 1e-10:
            raise ValueError("oracle ROI did not contain every human mask vertex")
        # Only remove floating-point epsilon at an image boundary.  This is not
        # geometric clipping: derive_oracle_roi has already included all data.
        transformed.append(np.clip(value, 0.0, 1.0))
    return transformed


def quantize_polygons_to_image_raster(
    polygons: Sequence[np.ndarray], image_hw: tuple[int, int]
) -> list[np.ndarray]:
    height, width = map(int, image_hw)
    scale = np.array([width, height], dtype=np.float64)
    return [np.rint(np.asarray(polygon, dtype=np.float64) * scale) / scale for polygon in polygons]


def repeat_vertices_without_interpolation(
    polygon: np.ndarray, target: int = ULTRALYTICS_SEGMENT_POINTS
) -> np.ndarray:
    """Reach Ultralytics' fixed segment length without changing any edge."""

    polygon = np.asarray(polygon, dtype=np.float64)
    if not 3 <= len(polygon) <= target:
        raise ValueError(f"polygon vertex count must be in 3..{target}")
    indices = (np.arange(target, dtype=np.int64) * len(polygon)) // target
    repeated = polygon[indices]
    if len(repeated) != target or not all(
        np.any(np.all(repeated == vertex, axis=1)) for vertex in polygon
    ):
        raise AssertionError("vertex repetition lost a source vertex")
    return repeated


def polygons_to_yolo_bytes(polygons: Sequence[np.ndarray]) -> bytes:
    lines: list[str] = []
    for polygon in polygons:
        values = repeat_vertices_without_interpolation(polygon).reshape(-1)
        if not np.isfinite(values).all() or float(values.min()) < 0.0 or float(values.max()) > 1.0:
            raise ValueError("YOLO segmentation vertices must be finite and normalized")
        # Seventeen significant digits round-trip an IEEE-754 binary64 value.
        # Shorter formatting moved half-pixel vertices in real sample 001583.
        lines.append("0 " + " ".join(f"{float(value):.17g}" for value in values))
    return (("\n".join(lines) + "\n") if lines else "").encode("utf-8")


def polygons_from_yolo_bytes(data: bytes) -> list[np.ndarray]:
    polygons: list[np.ndarray] = []
    for line_number, line in enumerate(data.decode("utf-8").splitlines(), 1):
        if not line.strip():
            continue
        values = np.asarray([float(value) for value in line.split()], dtype=np.float64)
        if len(values) < 7 or int(values[0]) != 0 or values[0] != 0 or (len(values) - 1) % 2:
            raise ValueError(f"invalid YOLO segment row {line_number}")
        polygons.append(values[1:].reshape(-1, 2))
    return polygons


def geometry_contract(record: Mapping[str, Any]) -> dict[str, Any]:
    polygons = human_polygons(record)
    full_hw = (int(record["image_height"]), int(record["image_width"]))
    full_mask = rasterize_polygons(polygons, full_hw)
    if not full_mask.any():
        raise ValueError(f"{record.get('sample_id')}: human polygon rasterizes to an empty mask")
    crop = derive_oracle_roi(record, polygons)
    crop_xyxy, basis = crop[:4], crop[4]
    roi_polygons = transform_polygons_to_roi(polygons, full_hw, crop_xyxy)
    raster_polygons = quantize_polygons_to_image_raster(polygons, full_hw)
    full_label = polygons_to_yolo_bytes(raster_polygons)
    roi_label = polygons_to_yolo_bytes(roi_polygons)
    full_roundtrip = rasterize_polygons(polygons_from_yolo_bytes(full_label), full_hw)
    x0, y0, x1, y1 = crop_xyxy
    expected_roi_mask = full_mask[y0:y1, x0:x1]
    roi_roundtrip = rasterize_polygons(
        polygons_from_yolo_bytes(roi_label), (y1 - y0, x1 - x0)
    )
    full_difference = int(np.count_nonzero(full_mask != full_roundtrip))
    roi_difference = int(np.count_nonzero(expected_roi_mask != roi_roundtrip))
    if full_difference or roi_difference:
        raise ValueError(
            f"{record.get('sample_id')}: polygon serialization changed the mask "
            f"(full={full_difference}, roi={roi_difference})"
        )
    topology = mask_topology(full_mask)
    return {
        "polygons": polygons,
        "roi_polygons": roi_polygons,
        "full_label_bytes": full_label,
        "roi_label_bytes": roi_label,
        "crop_xyxy": crop_xyxy,
        "roi_basis": basis,
        "full_mask": full_mask,
        "mask_topology": topology,
        "concave_polygon_count": sum(polygon_is_concave(polygon) for polygon in polygons),
        "full_roundtrip_difference_px": full_difference,
        "roi_roundtrip_difference_px": roi_difference,
    }


def geometry_audit(
    records: Sequence[Mapping[str, Any]],
    expected_counts: Mapping[str, int] = EXPECTED_COUNTS,
) -> dict[str, Any]:
    """Audit all polygon/ROI contracts without requiring image bytes."""

    split = validate_grouped_records(records, expected_counts)
    stats: Counter[str] = Counter()
    crop_fractions: list[float] = []
    hole_samples: list[str] = []
    fallback_samples: list[str] = []
    multiple_component_samples: list[str] = []
    for record in sorted(records, key=lambda value: str(value["sample_id"])):
        contract = geometry_contract(record)
        sample_id = str(record["sample_id"])
        source_split = str(record["split"])
        x0, y0, x1, y1 = contract["crop_xyxy"]
        full_h, full_w = contract["full_mask"].shape
        topology = contract["mask_topology"]
        fraction = ((x1 - x0) * (y1 - y0)) / (full_w * full_h)
        crop_fractions.append(fraction)
        stats["records"] += 1
        stats[f"{source_split}_records"] += 1
        stats["polygons"] += len(contract["polygons"])
        stats["concave_polygons"] += contract["concave_polygon_count"]
        stats["full_roundtrip_difference_px"] += contract["full_roundtrip_difference_px"]
        stats["roi_roundtrip_difference_px"] += contract["roi_roundtrip_difference_px"]
        stats[f"roi_basis_{contract['roi_basis']}"] += 1
        if topology["hole_count"]:
            hole_samples.append(sample_id)
            stats["raster_holes"] += topology["hole_count"]
        if topology["connected_components"] > 1:
            multiple_component_samples.append(sample_id)
        if contract["roi_basis"] == "visible_human_mask_fallback_no_cube_box":
            fallback_samples.append(sample_id)
    return {
        "schema": "yolo11n-seg-roi-geometry-audit-v1",
        "status": "PASS" if not stats["full_roundtrip_difference_px"] and not stats["roi_roundtrip_difference_px"] else "FAIL",
        "split": split,
        "statistics": dict(sorted(stats.items())),
        "crop_area_fraction": {
            "min": min(crop_fractions),
            "mean": sum(crop_fractions) / len(crop_fractions),
            "max": max(crop_fractions),
        },
        "raster_hole_samples": hole_samples,
        "multiple_component_sample_count": len(multiple_component_samples),
        "multiple_component_sample_examples": multiple_component_samples[:20],
        "mask_envelope_fallback_samples": fallback_samples,
        "interpretation": {
            "raster_holes": "preserved source polygon fill topology; no hole was synthesized",
            "concavity": "original human vertex order is retained",
            "roundtrip": "zero means serialized full and ROI YOLO polygons reproduce the reference raster exactly",
        },
    }


def image_to_label_path(relative_image: Path) -> Path:
    parts = list(relative_image.parts)
    if not parts or parts[0] != "images":
        raise ValueError(f"expected an images/... path, got {relative_image}")
    return Path("labels", *parts[1:]).with_suffix(".txt")


def write_list(path: Path, values: Sequence[Path]) -> None:
    path.write_text("".join(f"./{value.as_posix()}\n" for value in values), encoding="utf-8")


def write_data_yaml(path: Path, dataset_root: Path, validation_list: str) -> None:
    content = (
        f"path: {json.dumps(str(dataset_root.resolve()))}\n"
        "train: train.txt\n"
        f"val: {validation_list}\n"
        "names:\n"
        "  0: cube\n"
    )
    path.write_text(content, encoding="utf-8")


def write_link_or_copy(source: Path, destination: Path) -> str:
    try:
        os.link(source, destination)
        return "hardlink"
    except OSError:
        shutil.copyfile(source, destination)
        return "copy"


def freeze_artifact_manifest(root: Path) -> dict[str, Any]:
    """Hash every built input, reusing hashes for intentional hard links."""

    entries: list[dict[str, Any]] = []
    inode_hashes: dict[tuple[int, int, int], str] = {}
    excluded = {"artifact_manifest.json", "READY_NOT_TRAINED.json"}
    for path in sorted(value for value in root.rglob("*") if value.is_file()):
        relative = path.relative_to(root).as_posix()
        if relative in excluded:
            continue
        stat = path.stat()
        inode_key = (int(stat.st_dev), int(stat.st_ino), int(stat.st_size))
        digest = inode_hashes.get(inode_key)
        if digest is None:
            digest = sha256_file(path)
            inode_hashes[inode_key] = digest
        entries.append({"path": relative, "size_bytes": stat.st_size, "sha256": digest})
    return {
        "schema": "yolo11n-seg-roi-artifact-manifest-v1",
        "files": entries,
        "file_count": len(entries),
        "unique_storage_objects_hashed": len(inode_hashes),
        "excluded_self_and_ready_marker": sorted(excluded),
    }


def build_dataset(
    records: Sequence[Mapping[str, Any]],
    source_manifest: Path,
    real_zip: Path,
    output: Path,
    expected_counts: Mapping[str, int] = EXPECTED_COUNTS,
) -> dict[str, Any]:
    split_audit = validate_grouped_records(records, expected_counts)
    if output.exists():
        raise ValueError(f"output must be a new directory: {output}")
    temporary = output.parent / f"{output.name}.building-{os.getpid()}"
    if temporary.exists():
        raise ValueError(f"temporary build directory already exists: {temporary}")
    temporary.mkdir(parents=True)
    for subset in ("train", "development_roi", "development_full"):
        (temporary / "images" / subset).mkdir(parents=True)
        (temporary / "labels" / subset).mkdir(parents=True)

    train_paths: list[Path] = []
    development_roi_paths: list[Path] = []
    development_full_paths: list[Path] = []
    inventory: list[dict[str, Any]] = []
    stats: Counter[str] = Counter()
    crop_area_fractions: list[float] = []
    link_modes: Counter[str] = Counter()

    with zipfile.ZipFile(real_zip) as archive:
        for record in sorted(records, key=lambda value: str(value["sample_id"])):
            sample_id = str(record["sample_id"])
            split = str(record["split"])
            geometry = geometry_contract(record)
            source = record.get("source_image") or record.get("image") or {}
            member = str(source.get("member", ""))
            if not member:
                raise ValueError(f"{sample_id}: source ZIP member is missing")
            raw = archive.read(member)
            actual_sha = sha256_bytes(raw)
            expected_sha = str(source.get("sha256", ""))
            if expected_sha and actual_sha != expected_sha:
                raise ValueError(f"{sample_id}: source image SHA changed")
            image = cv2.imdecode(np.frombuffer(raw, dtype=np.uint8), cv2.IMREAD_COLOR)
            expected_hw = (int(record["image_height"]), int(record["image_width"]))
            if image is None or tuple(image.shape[:2]) != expected_hw:
                raise ValueError(f"{sample_id}: decoded image dimensions differ from annotations")
            suffix = Path(member).suffix.lower()
            if suffix not in SUPPORTED_IMAGE_SUFFIXES:
                raise ValueError(f"{sample_id}: unsupported source image suffix {suffix}")
            x0, y0, x1, y1 = geometry["crop_xyxy"]
            crop = image[y0:y1, x0:x1]
            encoded_ok, encoded_roi = cv2.imencode(
                ".png", crop, [cv2.IMWRITE_PNG_COMPRESSION, 3]
            )
            if not encoded_ok:
                raise RuntimeError(f"{sample_id}: ROI PNG encoding failed")
            roi_bytes = encoded_roi.tobytes()
            if split == "train":
                roi_paths = [Path("images") / "train" / f"{sample_id}_roi{index}.png" for index in range(TRAIN_ROI_REPEATS)]
                full_path = Path("images") / "train" / f"{sample_id}_full{suffix}"
                first_roi = temporary / roi_paths[0]
                first_roi.write_bytes(roi_bytes)
                link_modes["materialized"] += 1
                for roi_path in roi_paths[1:]:
                    link_modes[write_link_or_copy(first_roi, temporary / roi_path)] += 1
                first_roi_label = temporary / image_to_label_path(roi_paths[0])
                first_roi_label.write_bytes(geometry["roi_label_bytes"])
                link_modes["label_materialized"] += 1
                for roi_path in roi_paths[1:]:
                    mode = write_link_or_copy(first_roi_label, temporary / image_to_label_path(roi_path))
                    link_modes[f"label_{mode}"] += 1
                (temporary / full_path).write_bytes(raw)
                (temporary / image_to_label_path(full_path)).write_bytes(geometry["full_label_bytes"])
                train_paths.extend([*roi_paths, full_path])
            else:
                roi_paths = [Path("images") / "development_roi" / f"{sample_id}_roi.png"]
                full_path = Path("images") / "development_full" / f"{sample_id}_full{suffix}"
                (temporary / roi_paths[0]).write_bytes(roi_bytes)
                (temporary / image_to_label_path(roi_paths[0])).write_bytes(geometry["roi_label_bytes"])
                (temporary / full_path).write_bytes(raw)
                (temporary / image_to_label_path(full_path)).write_bytes(geometry["full_label_bytes"])
                development_roi_paths.extend(roi_paths)
                development_full_paths.append(full_path)
            full_h, full_w = expected_hw
            crop_area_fraction = ((x1 - x0) * (y1 - y0)) / (full_w * full_h)
            crop_area_fractions.append(crop_area_fraction)
            topology = geometry["mask_topology"]
            stats[f"{split}_source_records"] += 1
            stats[f"{split}_polygons"] += len(geometry["polygons"])
            stats[f"{split}_concave_polygons"] += geometry["concave_polygon_count"]
            stats[f"{split}_positive_mask_pixels"] += topology["positive_pixels"]
            stats[f"{split}_records_with_multiple_components"] += int(topology["connected_components"] > 1)
            stats[f"{split}_records_with_raster_holes"] += int(topology["hole_count"] > 0)
            stats[f"{split}_raster_holes"] += topology["hole_count"]
            stats[f"roi_basis_{geometry['roi_basis']}"] += 1
            inventory.append({
                "sample_id": sample_id,
                "split": split,
                "video_id": str(record["video_id"]),
                "source_image": {
                    "zip_member": member,
                    "sha256": actual_sha,
                    "suffix": suffix,
                    "width": full_w,
                    "height": full_h,
                },
                "mask": {
                    "annotation_source": "human_labelme_polygon",
                    "provenance_class": "known_human",
                    "polygon_count": len(geometry["polygons"]),
                    "vertex_counts": [len(polygon) for polygon in geometry["polygons"]],
                    "serialized_vertices_per_polygon": ULTRALYTICS_SEGMENT_POINTS,
                    "concave_polygon_count": geometry["concave_polygon_count"],
                    **topology,
                    "full_label_sha256": sha256_bytes(geometry["full_label_bytes"]),
                    "roi_label_sha256": sha256_bytes(geometry["roi_label_bytes"]),
                    "full_roundtrip_difference_px": geometry["full_roundtrip_difference_px"],
                    "roi_roundtrip_difference_px": geometry["roi_roundtrip_difference_px"],
                },
                "roi": {
                    "crop_xyxy": list(geometry["crop_xyxy"]),
                    "crop_width": x1 - x0,
                    "crop_height": y1 - y0,
                    "crop_area_fraction_of_full": crop_area_fraction,
                    "context_fraction": ROI_CONTEXT_FRACTION,
                    "basis": geometry["roi_basis"],
                    "encoded_png_sha256": sha256_bytes(roi_bytes),
                },
                "views": {
                    "roi": [path.as_posix() for path in roi_paths],
                    "full": full_path.as_posix(),
                },
            })

    write_list(temporary / "train.txt", train_paths)
    write_list(temporary / "development_roi.txt", development_roi_paths)
    write_list(temporary / "development_full.txt", development_full_paths)
    write_jsonl(temporary / "source_inventory.jsonl", inventory)
    write_data_yaml(temporary / "data.yaml", output, "development_roi.txt")
    write_data_yaml(temporary / "data-development-roi.yaml", output, "development_roi.txt")
    write_data_yaml(temporary / "data-development-full.yaml", output, "development_full.txt")

    manifest = {
        "schema": SCHEMA,
        "source": {
            "unified_manifest": str(source_manifest.resolve()),
            "unified_manifest_sha256": sha256_file(source_manifest),
            "real_zip": str(real_zip.resolve()),
            "image_identity": "per-record SHA256 of original encoded bytes",
        },
        "split": split_audit,
        "lists": {
            "train_total_lines": len(train_paths),
            "train_roi_lines": int(expected_counts["train"]) * TRAIN_ROI_REPEATS,
            "train_full_lines": int(expected_counts["train"]),
            "development_roi_lines": len(development_roi_paths),
            "development_full_lines": len(development_full_paths),
            "training_roi_fraction": TRAIN_ROI_REPEATS / (TRAIN_ROI_REPEATS + 1),
            "training_full_fraction": 1 / (TRAIN_ROI_REPEATS + 1),
        },
        "roi_policy": {
            "context_fraction_per_axis": ROI_CONTEXT_FRACTION,
            "envelope": "union of all valid human cube boxes and all visible human mask vertices",
            "missing_box_fallback": "visible human mask envelope",
            "reason_for_mask_union": "all visible cube mask remains positive; no foreign positive region is trained as background",
            "integer_bounds": "floor lower edges, ceil upper edges, then clip to image",
        },
        "mask_contract": {
            "source": "weight-1 human LabelMe polygons joined by exact image SHA256",
            "class_id": 0,
            "class_name": "cube",
            "semantics": "all visible cube pixels; multiple polygons remain separate YOLO instances and are unioned downstream",
            "serialized_vertices_per_polygon": ULTRALYTICS_SEGMENT_POINTS,
            "coordinate_transform": "round source normalized vertex once in full-image pixels, then (pixel-crop_origin)/crop_extent",
            "concavity_and_occlusion": "original vertex order retained; no convex hull, simplification, pose fill, or inferred closure",
            "trainer_resampling_guard": "each polygon has exactly 1000 points made only by consecutive source-vertex repetition; Ultralytics 8.4.37 therefore skips linear interpolation",
            "raster_audit": "full and ROI labels must reproduce the source/cropped source mask with zero differing pixels",
            "topology_limit": "YOLO polygon behavior is verified by cv2.fillPoly; no separate negative/hole rings are invented",
        },
        "development_contract": {
            "development_roi.txt": "one fixed oracle ROI per grouped development source",
            "development_full.txt": "one untouched encoded full image per grouped development source",
            "selection_split": "data.yaml uses ROI development only; both lists must be evaluated and reported after training",
            "blind_status": "development; not independent facelet acceptance GT",
        },
        "statistics": dict(sorted(stats.items())),
        "crop_area_fraction": {
            "min": min(crop_area_fractions),
            "mean": sum(crop_area_fractions) / len(crop_area_fractions),
            "max": max(crop_area_fractions),
        },
        "duplicate_storage": dict(sorted(link_modes.items())),
        "metadata_sha256": {
            name: sha256_file(temporary / name)
            for name in (
                "train.txt",
                "development_roi.txt",
                "development_full.txt",
                "source_inventory.jsonl",
                "data.yaml",
                "data-development-roi.yaml",
                "data-development-full.yaml",
            )
        },
        "artifact_integrity": "artifact_manifest.json hashes every built input except itself and the READY marker",
    }
    write_json(temporary / "dataset_manifest.json", manifest)
    artifact_manifest = freeze_artifact_manifest(temporary)
    write_json(temporary / "artifact_manifest.json", artifact_manifest)
    write_json(
        temporary / "READY_NOT_TRAINED.json",
        {
            "schema": "yolo11n-seg-roi-dataset-ready-v1",
            "status": "READY_NOT_TRAINED",
            "dataset_manifest_sha256": sha256_file(temporary / "dataset_manifest.json"),
            "artifact_manifest_sha256": sha256_file(temporary / "artifact_manifest.json"),
        },
    )
    temporary.replace(output)
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--unified-manifest", type=Path, required=True)
    parser.add_argument("--real-zip", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--geometry-audit-output", type=Path)
    parser.add_argument("--audit-only", action="store_true")
    parser.add_argument("--expected-unified-sha256", default=EXPECTED_UNIFIED_SHA256)
    args = parser.parse_args()
    actual_manifest_sha = sha256_file(args.unified_manifest)
    if actual_manifest_sha.lower() != args.expected_unified_sha256.lower():
        parser.error(f"unified manifest SHA mismatch: {actual_manifest_sha}")
    records = load_manifest(args.unified_manifest)
    if args.geometry_audit_output or args.audit_only:
        audit = geometry_audit(records)
        audit["unified_manifest"] = str(args.unified_manifest.resolve())
        audit["unified_manifest_sha256"] = actual_manifest_sha
        if not args.geometry_audit_output:
            parser.error("--audit-only requires --geometry-audit-output")
        args.geometry_audit_output.parent.mkdir(parents=True, exist_ok=True)
        write_json(args.geometry_audit_output, audit)
        if args.audit_only:
            print(json.dumps(audit, indent=2, allow_nan=False))
            return
    if args.real_zip is None or args.output is None:
        parser.error("dataset build requires both --real-zip and --output")
    manifest = build_dataset(
        records,
        args.unified_manifest,
        args.real_zip,
        args.output,
    )
    print(
        json.dumps(
            {
                "status": "READY_NOT_TRAINED",
                "output": str(args.output.resolve()),
                "dataset_manifest_sha256": sha256_file(args.output / "dataset_manifest.json"),
                "lists": manifest["lists"],
                "split": manifest["split"],
            },
            indent=2,
            allow_nan=False,
        )
    )


if __name__ == "__main__":
    main()
