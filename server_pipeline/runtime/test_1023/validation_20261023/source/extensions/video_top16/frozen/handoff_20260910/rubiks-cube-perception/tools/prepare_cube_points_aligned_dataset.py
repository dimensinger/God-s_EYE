#!/usr/bin/env python3
"""Preserve frozen v1 crops and replace point boxes with original-box geometry.

No training, inference, recropping, synthetic images, or split changes occur.
Original real images are joined by SHA-256. Original point rows must match the
manual point order, class and position within six-decimal serialization error.
Boxes are intersected with the existing crop; raw manual points remain separate
evaluation targets when this intersection shifts a box center.
"""
from __future__ import annotations

import argparse
from collections import Counter
import copy
import hashlib
import json
import os
from pathlib import Path
import shutil

import cv2
import numpy as np


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def json_bytes(value) -> bytes:
    return (json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2) + "\n").encode("utf-8")


def jsonl_bytes(values) -> bytes:
    return "".join(json.dumps(value, ensure_ascii=False, allow_nan=False) + "\n" for value in values).encode("utf-8")


def read_jsonl(path):
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


def parse_labels(data: bytes, allowed_classes) -> np.ndarray:
    rows = [[float(value) for value in line.split()] for line in data.decode("utf-8").splitlines() if line.strip()]
    result = np.asarray(rows, dtype=np.float64).reshape(-1, 5)
    if not np.isfinite(result).all():
        raise ValueError("non-finite YOLO label")
    if len(result) and (not set(result[:, 0]).issubset(allowed_classes)
                        or (result[:, 1:] < 0).any() or (result[:, 1:] > 1).any()
                        or (result[:, 3:] <= 0).any()):
        raise ValueError("invalid YOLO label class or normalized geometry")
    return result


def match_original_point_rows(old_labels, manual_points, original_hw):
    """Validate annotation order rather than guessing a geometric association."""
    h, w = original_hw
    point_rows = old_labels[old_labels[:, 0] > 0]
    old_row_indices = np.flatnonzero(old_labels[:, 0] > 0)
    if len(point_rows) != len(manual_points):
        raise ValueError("original point count differs from raw manual annotation")
    errors = []
    for row, point in zip(point_rows, manual_points):
        expected_class = {"center": 1, "vertex": 2}[point["kind"]]
        expected_center = np.asarray(point["xy_original_px"], dtype=float) / [w, h]
        if row[0] != expected_class:
            raise ValueError("original point class/order differs from raw manual annotation")
        error = np.abs(row[1:3] - expected_center)
        if np.max(error) > 5.01e-7:
            raise ValueError("original point center differs beyond six-decimal rounding")
        errors.append(float(np.linalg.norm(error * [w, h])))
    return point_rows, old_row_indices, max(errors, default=0.0)


def transform_roi_labels(original_point_rows, original_row_indices, manual_points,
                         selected_indices, original_hw, crop_xyxy, v1_label_bytes):
    """Apply the same crop to the original box corners, preserving raw point GT."""
    h, w = original_hw
    x0, y0, x1, y1 = map(int, crop_xyxy)
    cw, ch = x1 - x0, y1 - y0
    if not (0 <= x0 < x1 <= w and 0 <= y0 < y1 <= h):
        raise ValueError("crop lies outside original image")
    expected_indices = [index for index, point in enumerate(manual_points)
                        if x0 <= point["xy_original_px"][0] < x1 and y0 <= point["xy_original_px"][1] < y1]
    if list(selected_indices) != expected_indices:
        raise ValueError("frozen ROI does not contain exactly all selected manual points")
    v1_labels = parse_labels(v1_label_bytes, {0, 1})
    if len(v1_labels) != len(selected_indices):
        raise ValueError("frozen ROI point target count differs")
    output, details, metric_points = [], [], []
    for target_index, point_index in enumerate(selected_indices):
        raw = manual_points[point_index]
        manual_xy = np.asarray(raw["xy_original_px"], dtype=np.float64)
        cls = {"center": 0, "vertex": 1}[raw["kind"]]
        frozen_center = v1_labels[target_index, 1:3] * [cw, ch] + [x0, y0]
        if v1_labels[target_index, 0] != cls or not np.allclose(frozen_center, manual_xy, atol=1e-7, rtol=0):
            raise ValueError("frozen v1 target point/class does not match raw manual point")
        old = original_point_rows[point_index]
        old_center, old_wh = old[1:3] * [w, h], old[3:5] * [w, h]
        original_box = np.concatenate([old_center - old_wh / 2, old_center + old_wh / 2])
        clipped_box = np.maximum(original_box, [x0, y0, x0, y0])
        clipped_box = np.minimum(clipped_box, [x1, y1, x1, y1])
        clipped_wh = clipped_box[2:] - clipped_box[:2]
        if (clipped_wh <= 0).any():
            raise ValueError("original point box has no positive intersection with frozen crop")
        clipped_center = (clipped_box[:2] + clipped_box[2:]) / 2
        target = np.concatenate([[cls], (clipped_center - [x0, y0]) / [cw, ch], clipped_wh / [cw, ch]])
        output.append(target)
        edges = [name for name, before, after in zip(("left", "top", "right", "bottom"), original_box, clipped_box) if abs(before - after) > 1e-10]
        detail = {"point_index": int(point_index), "original_label_row_index": int(original_row_indices[point_index]),
                  "class_id": cls, "manual_xy_original_px": manual_xy.tolist(),
                  "original_box_xyxy": original_box.tolist(), "clipped_box_xyxy": clipped_box.tolist(),
                  "target_box_center_original_px": clipped_center.tolist(), "clipped_edges": edges,
                  "target_center_minus_manual_px": (clipped_center - manual_xy).tolist(),
                  "target_center_shift_from_original_box_px": (clipped_center - old_center).tolist()}
        details.append(detail)
        metric_points.append({"class_id": cls, "xy_original_px": manual_xy.tolist()})
    label_bytes = "".join(f"{int(row[0])} " + " ".join(f"{value:.17g}" for value in row[1:]) + "\n" for row in output).encode("utf-8")
    parsed = parse_labels(label_bytes, {0, 1})
    for row, detail in zip(parsed, details):
        center = row[1:3] * [cw, ch] + [x0, y0]
        half = row[3:5] * [cw, ch] / 2
        reconstructed = np.concatenate([center - half, center + half])
        if not np.allclose(reconstructed, detail["clipped_box_xyxy"], atol=1e-8, rtol=0):
            raise ValueError("serialized crop box differs from original-box intersection")
    return label_bytes, details, metric_points


def _safe_relative(root, value):
    path = Path(value)
    if path.is_absolute() or ".." in path.parts or not path.parts:
        raise ValueError(f"unsafe artifact relative path: {value}")
    resolved = (root / path).resolve()
    if not resolved.is_relative_to(root.resolve()):
        raise ValueError(f"artifact escaped its dataset: {value}")
    return path


def _link_or_copy(source, destination):
    destination.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.link(source, destination)
        return "hardlink"
    except OSError:
        shutil.copyfile(source, destination)
        return "copy"


def freeze_files(root):
    files, cached = [], {}
    for path in sorted(item for item in root.rglob("*") if item.is_file()):
        if path.name == "artifact_manifest.json" and path.parent == root:
            continue
        stat = path.stat()
        key = stat.st_dev, stat.st_ino, stat.st_size
        if key not in cached:
            cached[key] = sha256_file(path)
        files.append({"path": path.relative_to(root).as_posix(), "size_bytes": stat.st_size, "sha256": cached[key]})
    return {"schema": "cube-cascade-artifact-manifest-v1", "files": files,
            "file_count": len(files), "unique_storage_objects_hashed": len(cached)}


def build_dataset(base, original_dataset, output, expected_base_manifest_sha256):
    base, original_dataset, output = Path(base).resolve(), Path(original_dataset).resolve(), Path(output).resolve()
    if output.exists() or output.is_relative_to(base) or output.is_relative_to(original_dataset):
        raise ValueError("output must be a new directory outside both source datasets")
    base_manifest_path = base / "dataset_manifest.json"
    if sha256_file(base_manifest_path) != expected_base_manifest_sha256:
        raise ValueError("frozen base dataset manifest SHA changed")
    manifest = json.loads(base_manifest_path.read_text(encoding="utf-8"))
    if manifest["schema"] != "cube-cascade-dataset-v1":
        raise ValueError("unsupported base dataset schema")
    if set(manifest["split_groups"]["train"]) & set(manifest["split_groups"]["development"]):
        raise ValueError("base video split leakage")
    artifact = json.loads((base / "artifact_manifest.json").read_text(encoding="utf-8"))
    verified_hashes = {}
    for entry in artifact["files"]:
        source = base / _safe_relative(base, entry["path"])
        stat = source.stat()
        key = stat.st_dev, stat.st_ino, stat.st_size
        if key not in verified_hashes:
            verified_hashes[key] = sha256_file(source)
        if stat.st_size != entry["size_bytes"] or verified_hashes[key] != entry["sha256"]:
            raise ValueError(f"frozen base artifact changed: {entry['path']}")
    sources = read_jsonl(base / "evaluation_sources.jsonl")
    by_id = {row["sample_id"]: row for row in sources}
    if len(by_id) != len(sources):
        raise ValueError("duplicate frozen source sample ID")
    index = {}
    for subset in ("real_train", "real_val"):
        for path in sorted((original_dataset / "images" / subset).iterdir()):
            if path.suffix.lower() in (".jpg", ".jpeg", ".png") and path.is_file():
                index.setdefault(sha256_file(path), []).append(path)
    originals, source_records, stats = {}, [], Counter()
    maximum_original_center_error = 0.0
    for row in sources:
        matches = index.get(row["source_image"]["sha256"], [])
        if len(matches) != 1:
            raise ValueError(f"{row['sample_id']}: expected one exact real-image SHA match, got {len(matches)}")
        image = matches[0]
        label = original_dataset / "labels" / image.parent.name / (image.stem + ".txt")
        old = parse_labels(label.read_bytes(), {0, 1, 2})
        im = cv2.imdecode(np.frombuffer(image.read_bytes(), dtype=np.uint8), cv2.IMREAD_COLOR)
        if im is None:
            raise ValueError(f"original image failed to decode: {image}")
        hw = im.shape[:2]
        point_rows, old_indices, center_error = match_original_point_rows(old, row["points"], hw)
        maximum_original_center_error = max(maximum_original_center_error, center_error)
        originals[row["sample_id"]] = (point_rows, old_indices, hw)
        source_records.append({"sample_id": row["sample_id"], "split": row["split"], "video_id": row["video_id"],
            "original_image": str(image), "image_sha256": row["source_image"]["sha256"],
            "original_label": str(label), "label_sha256": sha256_file(label), "original_hw": hw,
            "point_count": len(point_rows), "cube_count": int(np.count_nonzero(old[:, 0] == 0)),
            "max_manual_center_error_px": center_error})
        stats["source_images_sha_matched"] += 1
        stats["source_points_validated"] += len(point_rows)
    temporary = output.with_name(output.name + f".building-{os.getpid()}")
    temporary.mkdir(parents=True, exist_ok=False)
    list_paths = {value for stage in manifest["stages"].values()
                  for key, value in stage.items() if key in ("train", "val", "development_perturbed")}
    changed_paths, unchanged_paths, list_audit = [], [], []
    source_file_records = {entry["path"]: entry for entry in artifact["files"]}
    for entry in artifact["files"]:
        relative = _safe_relative(base, entry["path"])
        source, destination = base / relative, temporary / relative
        if relative.as_posix() == "dataset_manifest.json" or (relative.parts[:2] == ("points", "labels")):
            continue
        destination.parent.mkdir(parents=True, exist_ok=True)
        if relative.as_posix() in list_paths:
            original_bytes = source.read_bytes()
            relative_images = []
            for line in original_bytes.decode("utf-8").splitlines():
                if not line.strip():
                    continue
                image = Path(line)
                if not image.is_absolute() or not image.is_relative_to(base):
                    raise ValueError("frozen list contains a non-absolute or foreign image path")
                relative_images.append(image.relative_to(base))
            relocated = "".join((output / image).as_posix() + "\n" for image in relative_images).encode("utf-8")
            destination.write_bytes(relocated)
            saved = temporary / "source_lists" / relative
            saved.parent.mkdir(parents=True, exist_ok=True)
            saved.write_bytes(original_bytes)
            list_audit.append({"path": relative.as_posix(), "source_list_sha256": entry["sha256"],
                               "relocated_list_sha256": hashlib.sha256(relocated).hexdigest(),
                               "sample_count": len(relative_images), "relative_paths_and_order_identical": True})
            changed_paths.append(relative.as_posix())
        elif relative.suffix == ".yaml" and len(relative.parts) == 1:
            content = source.read_text(encoding="utf-8")
            old_token, new_token = json.dumps(str(base), ensure_ascii=True), json.dumps(str(output), ensure_ascii=True)
            if old_token not in content:
                raise ValueError("expected absolute base root in data YAML")
            destination.write_text(content.replace(old_token, new_token), encoding="utf-8")
            changed_paths.append(relative.as_posix())
        else:
            stats["unchanged_" + _link_or_copy(source, destination)] += 1
            unchanged_paths.append(relative.as_posix())
    archive = temporary / "source_dataset"
    archive.mkdir()
    shutil.copyfile(base_manifest_path, archive / "dataset_manifest.json")
    shutil.copyfile(base / "artifact_manifest.json", archive / "artifact_manifest.json")
    alignments, boundary, metric_gt, output_labels = [], [], [], set()
    for roi in read_jsonl(base / "sample_provenance.jsonl"):
        if roi["stage"] != "roi":
            continue
        sid = roi["sample_id"]
        image_rel = _safe_relative(base, roi["image"])
        label_rel = Path("points", "labels", roi["subset"], image_rel.stem + ".txt")
        if label_rel.as_posix() in output_labels:
            raise ValueError("duplicate ROI label output")
        output_labels.add(label_rel.as_posix())
        point_rows, old_indices, hw = originals[sid]
        new_bytes, details, points = transform_roi_labels(point_rows, old_indices, by_id[sid]["points"],
            roi["point_indices"], hw, roi["crop_xyxy"], (base / label_rel).read_bytes())
        target = temporary / label_rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(new_bytes)
        if target.samefile(base / label_rel):
            raise AssertionError("new point label aliases the original inode")
        stats["roi_labels_written"] += 1
        stats["roi_point_boxes_written"] += len(details)
        stats[f"roi_{roi['subset']}_images"] += 1
        changed_paths.append(label_rel.as_posix())
        alignment = {"sample_id": sid, "image": image_rel.as_posix(), "label": label_rel.as_posix(),
                     "subset": roi["subset"], "crop_xyxy": roi["crop_xyxy"], "original_hw": hw,
                     "base_label_sha256": source_file_records[label_rel.as_posix()]["sha256"],
                     "new_label_sha256": hashlib.sha256(new_bytes).hexdigest(), "points": details}
        alignments.append(alignment)
        for detail in details:
            if detail["clipped_edges"]:
                boundary.append({"sample_id": sid, "image": image_rel.as_posix(), "crop_xyxy": roi["crop_xyxy"], **detail})
                stats["boundary_clipped_boxes"] += 1
                for edge in detail["clipped_edges"]:
                    stats["clipped_" + edge] += 1
        if roi["subset"] == "development":
            metric_gt.append({"image": image_rel.as_posix(), "sample_id": sid, "crop_xyxy": roi["crop_xyxy"],
                              "original_hw": hw, "points": points})
    expected_labels = {entry["path"] for entry in artifact["files"] if Path(entry["path"]).parts[:2] == ("points", "labels")}
    if output_labels != expected_labels:
        raise ValueError("new point label membership differs from frozen dataset")
    expected_metric_images = {Path(line).relative_to(base).as_posix() for line in (base / manifest["stages"]["points"]["val"]).read_text().splitlines() if line.strip()}
    if {row["image"] for row in metric_gt} != expected_metric_images or len(metric_gt) != len(expected_metric_images):
        raise ValueError("raw manual point metric GT does not cover validation list exactly")
    (temporary / "source_original_label_manifest.jsonl").write_bytes(jsonl_bytes(source_records))
    (temporary / "point_alignment.jsonl").write_bytes(jsonl_bytes(alignments))
    (temporary / "boundary_clips.jsonl").write_bytes(jsonl_bytes(boundary))
    (temporary / "point_metric_gt.jsonl").write_bytes(jsonl_bytes(metric_gt))
    # Every unchanged frozen input was linked/copied from a verified source;
    # verify independent destination bytes without rehashing shared inodes.
    for relative in unchanged_paths:
        target = temporary / relative
        stat = target.stat()
        key = stat.st_dev, stat.st_ino, stat.st_size
        if key not in verified_hashes:
            verified_hashes[key] = sha256_file(target)
        if verified_hashes[key] != source_file_records[relative]["sha256"]:
            raise ValueError(f"unchanged output bytes differ: {relative}")
    for entry in artifact["files"]:
        if Path(entry["path"]).parts[:2] == ("points", "labels") and sha256_file(base / entry["path"]) != entry["sha256"]:
            raise ValueError("base point labels changed during preparation")
    if sha256_file(base_manifest_path) != expected_base_manifest_sha256:
        raise ValueError("base manifest changed during preparation")
    max_clip_shift = max((float(np.linalg.norm(row["target_center_shift_from_original_box_px"])) for row in boundary), default=0.0)
    audit = {"schema": "cube-points-alignment-audit-v2", "status": "PASS", "statistics": dict(stats),
             "maximum_original_manual_center_error_px": maximum_original_center_error,
             "maximum_clipped_box_center_shift_original_px": max_clip_shift,
             "source_original_label_manifest_sha256": sha256_file(temporary / "source_original_label_manifest.jsonl"),
             "base_dataset_manifest_sha256": expected_base_manifest_sha256,
             "base_artifact_manifest_sha256": sha256_file(base / "artifact_manifest.json"),
             "original_data_yaml_sha256": sha256_file(original_dataset / "data.yaml"),
             "new_point_labels_independent_inodes": True, "base_point_labels_rehashed_unchanged": True,
             "unchanged_source_input_count": len(unchanged_paths), "list_relocation": list_audit,
             "development_point_metric_gt_rows": len(metric_gt), "changed_base_relative_paths": sorted(changed_paths)}
    (temporary / "alignment_audit.json").write_bytes(json_bytes(audit))
    result = copy.deepcopy(manifest)
    result["dataset_revision"] = "cube-points-alignment-v2"
    result["crop_policy"].pop("point_box_px_at_256", None)
    result["crop_policy"]["point_box_policy"] = "original_full_image_box_intersection_with_frozen_crop"
    result["supervision_alignment"] = {"method": "original_box_affine_to_v1_crop",
        "source_original_label_manifest_sha256": audit["source_original_label_manifest_sha256"],
        "base_dataset_manifest_sha256": expected_base_manifest_sha256,
        "image_bytes_identical_to_v1": True, "sample_list_relative_paths_and_order_identical_to_v1": True,
        "list_absolute_root_relocated": True, "frozen_original_lists_byte_identical": True,
        "split_and_sample_provenance_bytes_identical": True, "audit": "alignment_audit.json",
        "box_clipping_records": "boundary_clips.jsonl", "point_metric_gt": "point_metric_gt.jsonl",
        "point_metric_gt_basis": "raw_manual_point_not_clipped_box_center", "synthetic_images_added": 0,
        "cube_auxiliary_supervision_restored_in_points_head": False}
    result["training_started"] = False
    (temporary / "dataset_manifest.json").write_bytes(json_bytes(result))
    (temporary / "artifact_manifest.json").write_bytes(json_bytes(freeze_files(temporary)))
    temporary.rename(output)
    return {"output": str(output), "dataset_manifest_sha256": sha256_file(output / "dataset_manifest.json"),
            "artifact_manifest_sha256": sha256_file(output / "artifact_manifest.json"), "audit": audit}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-dataset", type=Path, required=True)
    parser.add_argument("--original-dataset", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--expected-base-manifest-sha256", required=True)
    args = parser.parse_args()
    result = build_dataset(args.base_dataset, args.original_dataset, args.output, args.expected_base_manifest_sha256)
    result["audit"].pop("changed_base_relative_paths", None)
    print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
