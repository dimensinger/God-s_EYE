#!/usr/bin/env python3
"""Build the frozen YOLOv8n-P2 comparison dataset without changing sources.

Real images and raw manual points come from the unified provenance manifest and
its original ZIP.  The existing 10k synthetic YOLO set is referenced in place
and is training-only.  Development contains only the grouped real split.
"""

from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import math
import os
from pathlib import Path
import random
import shutil
import sys
from typing import Any, Iterable, Mapping
import zipfile


SCHEMA = "yolo-point-grouped-dataset-v1"
CLASS_ID = {"center": 1, "vertex": 2}
POINT_BOX = {"center": 0.020, "vertex": 0.015}


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_json(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")


def write_jsonl(path: Path, values: Iterable[Mapping[str, Any]]) -> None:
    with path.open("w", encoding="utf-8", newline="\n") as stream:
        for value in values:
            stream.write(json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False) + "\n")


def load_manifest(path: Path) -> list[dict[str, Any]]:
    text = path.read_text(encoding="utf-8")
    if text.lstrip().startswith("["):
        value = json.loads(text)
    else:
        value = [json.loads(line) for line in text.splitlines() if line.strip()]
    if not isinstance(value, list):
        raise ValueError("real manifest must be a JSON array or JSONL records")
    return value


def normalized_box_edges(x: float, y: float, width: float, height: float) -> tuple[float, float, float, float]:
    return x - width / 2, y - height / 2, x + width / 2, y + height / 2


def validate_yolo_row(values: list[float]) -> dict[str, Any]:
    if len(values) != 5 or not np.isfinite(values).all():
        raise ValueError("YOLO row must contain five finite values")
    label = int(values[0])
    if values[0] != label or label not in (0, 1, 2):
        raise ValueError("YOLO class must be integer 0, 1, or 2")
    x, y, width, height = values[1:]
    if not 0 <= x <= 1 or not 0 <= y <= 1 or not 0 < width <= 1 or not 0 < height <= 1:
        raise ValueError("YOLO center/size must lie in the unit interval")
    edges = normalized_box_edges(x, y, width, height)
    return {"class_id": label, "box_crosses_image_boundary": not all(0 <= value <= 1 for value in edges)}


def real_yolo_labels(record: Mapping[str, Any]) -> tuple[list[str], list[dict[str, Any]], Counter[str]]:
    width, height = float(record["image_width"]), float(record["image_height"])
    if min(width, height) <= 0:
        raise ValueError(f"{record.get('sample_id')}: invalid image dimensions")
    lines: list[str] = []
    provenance: list[dict[str, Any]] = []
    issues: Counter[str] = Counter()
    for instance_index, instance in enumerate(record.get("cube_instances") or []):
        box = instance.get("bbox_xyxy")
        if box is None or len(box) != 4:
            issues["missing_or_incomplete_cube_rectangle"] += 1
            continue
        x0, y0, x1, y1 = map(float, box)
        left, right = sorted((x0, x1))
        top, bottom = sorted((y0, y1))
        x, y = (left + right) / (2 * width), (top + bottom) / (2 * height)
        bw, bh = (right - left) / width, (bottom - top) / height
        values = [0.0, x, y, bw, bh]
        audit = validate_yolo_row(values)
        issues["box_crosses_image_boundary"] += int(audit["box_crosses_image_boundary"])
        line = f"0 {x:.9f} {y:.9f} {bw:.9f} {bh:.9f}"
        lines.append(line)
        provenance.append({
            "line_index": len(lines) - 1,
            "class_id": 0,
            "source": "manual_labelme_cube_rectangle",
            "source_instance_index": instance_index,
            "bbox_xyxy_original_px": [left, top, right, bottom],
            "xywh_normalized_unrounded": [x, y, bw, bh],
        })
    for point_index, point in enumerate(record.get("points") or []):
        kind = str(point.get("kind"))
        if kind not in CLASS_ID:
            raise ValueError(f"{record.get('sample_id')}: unsupported point kind {kind}")
        px, py = map(float, point["xy_original_px"])
        x, y = px / width, py / height
        side = POINT_BOX[kind]
        values = [float(CLASS_ID[kind]), x, y, side, side]
        audit = validate_yolo_row(values)
        issues["point_box_crosses_image_boundary"] += int(audit["box_crosses_image_boundary"])
        line = f"{CLASS_ID[kind]} {x:.9f} {y:.9f} {side:.6f} {side:.6f}"
        rounded = [float(value) for value in line.split()[1:3]]
        error_px = math.hypot((rounded[0] - x) * width, (rounded[1] - y) * height)
        lines.append(line)
        provenance.append({
            "line_index": len(lines) - 1,
            "class_id": CLASS_ID[kind],
            "kind": kind,
            "source": "raw_manual_labelme_point",
            "source_point_index": point_index,
            "xy_original_px": [px, py],
            "xy_normalized_unrounded": [x, y],
            "quantization_error_px": error_px,
            "fixed_box_size_is_encoding_not_uncertainty": side,
            "instance_id": point.get("instance_id"),
            "instance_assignment": point.get("instance_assignment"),
        })
    return lines, provenance, issues


def synthetic_inventory(image_dir: Path, label_dir: Path) -> tuple[list[dict[str, Any]], Counter[str]]:
    labels = sorted(label_dir.glob("*.txt"))
    records: list[dict[str, Any]] = []
    totals: Counter[str] = Counter()
    for label_path in labels:
        matches = [image_dir / (label_path.stem + suffix) for suffix in (".jpg", ".jpeg", ".png", ".JPG", ".PNG")]
        matches = [path for path in matches if path.is_file()]
        if len(matches) != 1:
            raise ValueError(f"{label_path.stem}: expected one synthetic image, found {len(matches)}")
        image_path = matches[0]
        class_counts: Counter[int] = Counter()
        boundary_counts: Counter[int] = Counter()
        malformed = 0
        for line_number, line in enumerate(label_path.read_text(encoding="utf-8-sig").splitlines(), 1):
            if not line.strip():
                continue
            try:
                values = [float(value) for value in line.split()]
                audit = validate_yolo_row(values)
            except (ValueError, OverflowError) as exc:
                malformed += 1
                raise ValueError(f"{label_path}:{line_number}: {exc}") from exc
            label = int(values[0])
            class_counts[label] += 1
            boundary_counts[label] += int(audit["box_crosses_image_boundary"])
        totals["files"] += 1
        totals["malformed_lines"] += malformed
        for label in range(3):
            totals[f"class_{label}_lines"] += class_counts[label]
            totals[f"class_{label}_boundary_crossings"] += boundary_counts[label]
            totals[f"files_with_class_{label}"] += int(class_counts[label] > 0)
        records.append({
            "sample_id": "synthetic:" + label_path.stem,
            "split": "train",
            "provenance_class": "synthetic_geometry_projection",
            "image_path": str(image_path.resolve()),
            "image_size_bytes": image_path.stat().st_size,
            "image_sha256": sha256_file(image_path),
            "label_path": str(label_path.resolve()),
            "label_size_bytes": label_path.stat().st_size,
            "label_sha256": sha256_file(label_path),
            "class_counts": {str(label): class_counts[label] for label in range(3)},
            "box_boundary_crossings": {str(label): boundary_counts[label] for label in range(3)},
            "point_coordinates": "YOLO box centers; widths/heights are fixed encoding for classes 1/2",
            "camera_metadata_in_retained_sample": False,
            "semantic_point_identity_in_retained_yolo_label": False,
            "blind_eligible": False,
        })
    return records, totals


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--real-manifest", type=Path, required=True)
    parser.add_argument("--real-zip", type=Path, required=True)
    parser.add_argument("--synthetic-images", type=Path, required=True)
    parser.add_argument("--synthetic-labels", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--real-repeat", type=int, default=4)
    parser.add_argument("--seed", type=int, default=20260911)
    parser.add_argument("--expected-real", type=int, default=2607)
    parser.add_argument("--expected-train-real", type=int, default=2195)
    parser.add_argument("--expected-development-real", type=int, default=412)
    parser.add_argument("--expected-synthetic", type=int, default=10000)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("output must be a new directory")
    if not 1 <= args.real_repeat <= 10:
        parser.error("real-repeat must be between 1 and 10")
    temporary = args.output.parent / (args.output.name + f".building-{os.getpid()}")
    if temporary.exists():
        parser.error(f"temporary build directory already exists: {temporary}")
    temporary.mkdir(parents=True)
    try:
        records = load_manifest(args.real_manifest)
        if len(records) != args.expected_real:
            raise ValueError(f"expected {args.expected_real} real records, found {len(records)}")
        split_counts = Counter(str(record.get("split")) for record in records)
        if split_counts != Counter(train=args.expected_train_real, development=args.expected_development_real):
            raise ValueError(f"unexpected grouped split counts: {split_counts}")
        train_videos = {str(row.get("video_id")) for row in records if row.get("split") == "train"}
        development_videos = {str(row.get("video_id")) for row in records if row.get("split") == "development"}
        overlap = sorted(train_videos & development_videos)
        if overlap:
            raise ValueError(f"video leakage between train and development: {overlap}")
        for split in ("train", "development"):
            (temporary / "images" / f"real_{split}").mkdir(parents=True)
            (temporary / "labels" / f"real_{split}").mkdir(parents=True)
        real_inventory: list[dict[str, Any]] = []
        real_stats: Counter[str] = Counter()
        with zipfile.ZipFile(args.real_zip) as archive:
            for record in sorted(records, key=lambda row: str(row.get("sample_id"))):
                sample_id = str(record.get("sample_id"))
                if not sample_id or Path(sample_id).name != sample_id:
                    raise ValueError(f"unsafe sample ID: {sample_id}")
                split = str(record["split"])
                source = record.get("source_image") or record.get("image") or {}
                member = str(source.get("member"))
                raw = archive.read(member)
                actual_sha = sha256_bytes(raw)
                expected_sha = source.get("sha256")
                if expected_sha and actual_sha != expected_sha:
                    raise ValueError(f"{sample_id}: ZIP image SHA changed")
                suffix = Path(member).suffix.lower()
                if suffix not in (".jpg", ".jpeg", ".png"):
                    raise ValueError(f"{sample_id}: unsupported image suffix {suffix}")
                relative_image = Path("images") / f"real_{split}" / (sample_id + suffix)
                relative_label = Path("labels") / f"real_{split}" / (sample_id + ".txt")
                (temporary / relative_image).write_bytes(raw)
                lines, label_provenance, issues = real_yolo_labels(record)
                label_bytes = (("\n".join(lines) + "\n") if lines else "").encode("utf-8")
                (temporary / relative_label).write_bytes(label_bytes)
                kind_counts = Counter(point["kind"] for point in record.get("points") or [])
                completeness = record.get("point_completeness") or {}
                for kind in ("vertex", "center"):
                    real_stats[f"{split}_{kind}_points"] += kind_counts[kind]
                    real_stats[f"{split}_{kind}_incomplete_records"] += int(not bool(completeness.get(kind, False)))
                real_stats[f"{split}_images"] += 1
                real_stats[f"{split}_cube_boxes"] += len(record.get("cube_instances") or [])
                real_stats.update({f"{split}_{key}": value for key, value in issues.items()})
                real_inventory.append({
                    "sample_id": sample_id,
                    "split": split,
                    "video_id": str(record.get("video_id")),
                    "frame_idx": record.get("frame_idx"),
                    "image_path": str((args.output / relative_image).resolve()),
                    "image_relative_path": relative_image.as_posix(),
                    "image_size_bytes": len(raw),
                    "image_sha256": actual_sha,
                    "source_zip": str(args.real_zip.resolve()),
                    "source_zip_member": member,
                    "source_annotation_sha256": (record.get("annotation") or {}).get("sha256"),
                    "label_path": str((args.output / relative_label).resolve()),
                    "label_relative_path": relative_label.as_posix(),
                    "label_sha256": sha256_bytes(label_bytes),
                    "label_line_count": len(lines),
                    "label_provenance": label_provenance,
                    "point_counts": {kind: kind_counts[kind] for kind in ("vertex", "center")},
                    "point_completeness": completeness,
                    "incomplete_class_semantics": "standard YOLO cannot ignore one unknown class; retained and declared for comparison",
                    "teacher_exposure": record.get("teacher_exposure"),
                    "blind_eligible": False,
                    "identity_supervision": "none; vertex/center are unordered types",
                })
        synthetic, synthetic_stats = synthetic_inventory(args.synthetic_images, args.synthetic_labels)
        if len(synthetic) != args.expected_synthetic:
            raise ValueError(f"expected {args.expected_synthetic} synthetic records, found {len(synthetic)}")
        real_train_paths = [row["image_path"] for row in real_inventory if row["split"] == "train"]
        development_paths = [row["image_path"] for row in real_inventory if row["split"] == "development"]
        synthetic_paths = [row["image_path"] for row in synthetic]
        train_lines = synthetic_paths + [path for _ in range(args.real_repeat) for path in real_train_paths]
        random.Random(args.seed).shuffle(train_lines)
        (temporary / "train.txt").write_text("\n".join(train_lines) + "\n", encoding="utf-8", newline="\n")
        (temporary / "development.txt").write_text("\n".join(development_paths) + "\n", encoding="utf-8", newline="\n")
        data_yaml = (
            f"path: {args.output.resolve()}\n"
            "train: train.txt\n"
            "val: development.txt\n\n"
            "names:\n  0: cube\n  1: center\n  2: vertex\n"
        )
        (temporary / "data.yaml").write_text(data_yaml, encoding="utf-8", newline="\n")
        write_jsonl(temporary / "real_manifest.jsonl", real_inventory)
        write_jsonl(temporary / "synthetic_manifest.jsonl", synthetic)
        summary = {
            "schema": SCHEMA,
            "generated_by": str(Path(__file__).resolve()),
            "generated_by_sha256": sha256_file(Path(__file__)),
            "seed": args.seed,
            "class_order": {"0": "cube", "1": "center", "2": "vertex"},
            "point_box_encoding": {"center": 0.020, "vertex": 0.015, "meaning": "fixed YOLO encoding, not uncertainty"},
            "real_source": {
                "manifest": str(args.real_manifest.resolve()),
                "manifest_sha256": sha256_file(args.real_manifest),
                "zip": str(args.real_zip.resolve()),
                "zip_sha256": sha256_file(args.real_zip),
                "records": len(real_inventory),
                "split_counts": dict(sorted(split_counts.items())),
                "train_video_groups": len(train_videos),
                "development_video_groups": len(development_videos),
                "video_group_overlap": overlap,
                "stats": dict(sorted(real_stats.items())),
                "raw_point_precision_preserved_in": "real_manifest.jsonl label_provenance; YOLO text uses 9 normalized decimals",
            },
            "synthetic_source": {
                "images": str(args.synthetic_images.resolve()),
                "labels": str(args.synthetic_labels.resolve()),
                "records": len(synthetic),
                "stats": dict(sorted(synthetic_stats.items())),
                "usage": "train_only_once_per_epoch",
                "camera_status": "per-image camera metadata absent from retained v6 image/YOLO pair",
                "point_status": "classes 1/2 use projected point centers; no semantic point identity in YOLO rows",
            },
            "lists": {
                "train_total_lines": len(train_lines),
                "synthetic_train_lines": len(synthetic_paths),
                "real_train_unique": len(real_train_paths),
                "real_train_repeat": args.real_repeat,
                "real_train_lines": len(real_train_paths) * args.real_repeat,
                "development_total_lines": len(development_paths),
                "development_content": "real grouped development only",
            },
            "quality_status": "TRAINING_AND_DEVELOPMENT_ONLY_NOT_BLIND_FACELET_GT",
            "limitations": [
                "standard YOLO detection loss cannot express per-class unknown labels in incomplete real records",
                "cube/center/vertex labels are unordered types and carry no cube-instance or facelet identity",
                "synthetic camera parameters are not retained in this frozen dataset",
                "development images were exposed to legacy teacher selection and are not a blind test",
            ],
        }
        write_json(temporary / "dataset_manifest.json", summary)
        readme = """# YOLO point grouped v1\n\nThis frozen comparison dataset preserves the manual 2607-image video split.\n`train.txt` contains each of the 10k retained synthetic samples once and each\nreal training image four times. `development.txt` contains only 412 real images.\n\nClasses are cube=0, center=1, vertex=2. Point-box width and height are fixed\nencoding values, never localization variance. Per-class annotation completeness\nand every raw point coordinate remain in `real_manifest.jsonl`. Standard YOLO\ncannot mask an unknown class for one image, so those records are declared rather\nthan silently called complete. No row supplies point identity or facelet GT.\n"""
        (temporary / "README.md").write_text(readme, encoding="utf-8", newline="\n")
        artifact_files = [temporary / name for name in (
            "dataset_manifest.json", "real_manifest.jsonl", "synthetic_manifest.jsonl",
            "train.txt", "development.txt", "data.yaml", "README.md",
        )]
        write_json(temporary / "artifact_manifest.json", {
            "schema": "artifact-manifest-v1",
            "files": [
                {"path": path.name, "bytes": path.stat().st_size, "sha256": sha256_file(path)}
                for path in artifact_files
            ],
            "image_and_label_payloads": "covered individually by real_manifest.jsonl and synthetic_manifest.jsonl",
        })
        temporary.rename(args.output)
    except Exception:
        # The final path remains absent.  Keep a failed build for diagnosis rather
        # than deleting user-visible evidence or any source data.
        print(f"build failed; partial output retained at {temporary}", file=sys.stderr)
        raise
    print(json.dumps({
        "output": str(args.output.resolve()),
        "real_records": len(real_inventory),
        "synthetic_records": len(synthetic),
        "train_lines": len(train_lines),
        "development_lines": len(development_paths),
    }, indent=2))


if __name__ == "__main__":
    # Imported late so the script stays standard-library-only except for numeric
    # validation; the server training environment already supplies NumPy.
    import numpy as np
    main()
