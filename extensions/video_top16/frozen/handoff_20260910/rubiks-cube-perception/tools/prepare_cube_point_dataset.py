#!/usr/bin/env python3
"""Freeze real cube point/mask annotations into provenance-aware manifests.

The remote phase is deliberately read-only: a Python inventory program is sent
to an existing interpreter over SSH and emits JSON on stdout.  All generated
files are written locally.  The resulting split is suitable for development,
but is never described as an independent blind test because both legacy models
have already seen or selected on these sources.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import subprocess
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable, Mapping


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from training.cube_perception.data import (  # noqa: E402
    assign_group_splits,
    audit_split_leakage,
    parse_labelme_points,
    segmentation_source_group,
)


SCHEMA_VERSION = "cube-perception-manifest-v1"
DEFAULT_OUTPUT = REPO_ROOT / "artifacts" / "data" / "cube_point_dataset_20260911"


REMOTE_INVENTORY_PROGRAM = r'''
import collections
import hashlib
import json
import os
import re
import zipfile
from pathlib import Path

CFG = json.loads(__CONFIG_JSON__)


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def file_evidence(path):
    path = Path(path)
    return {
        "path": str(path),
        "exists": path.is_file(),
        "size_bytes": path.stat().st_size if path.is_file() else None,
        "sha256": sha256_file(path) if path.is_file() else None,
    }


def read_json_bytes(raw, source):
    try:
        return json.loads(raw.decode("utf-8-sig"))
    except Exception as exc:
        raise RuntimeError("invalid JSON at %s: %s" % (source, exc))


def image_for_label(label_path, image_dir):
    for suffix in (".jpg", ".jpeg", ".png", ".bmp", ".JPG", ".PNG"):
        candidate = image_dir / (label_path.stem + suffix)
        if candidate.is_file():
            return candidate
    return None


def segmentation_group(stem):
    value = re.sub(r"_aug[0-9]+$", "", stem, flags=re.I)
    value = re.sub(r"_(?:jpg|jpeg|png)\.rf\.[0-9a-f]+$", "", value, flags=re.I)
    return value


def provenance_class(stem):
    group = segmentation_group(stem)
    if group.startswith("REAL_A_标注完毕_") or group.startswith("REAL_B_标注完毕_"):
        return "known_human"
    if group.startswith("real_"):
        return "unknown"
    return "unknown"


def parse_yolo_detection(path):
    rows = []
    malformed = 0
    if not path.is_file():
        return rows, 1
    for line_number, line in enumerate(path.read_text(encoding="utf-8-sig").splitlines(), 1):
        parts = line.split()
        if not parts:
            continue
        try:
            values = [float(value) for value in parts]
        except ValueError:
            malformed += 1
            continue
        if len(values) != 5 or int(values[0]) not in (0, 1, 2):
            malformed += 1
            continue
        rows.append({
            "class_id": int(values[0]),
            "xywh_normalized": values[1:],
            "line_number": line_number,
        })
    return rows, malformed


def parse_yolo_segmentation(path):
    polygons = []
    malformed = 0
    for line_number, line in enumerate(path.read_text(encoding="utf-8-sig").splitlines(), 1):
        parts = line.split()
        if not parts:
            continue
        try:
            class_id = int(float(parts[0]))
            coordinates = [float(value) for value in parts[1:]]
        except ValueError:
            malformed += 1
            continue
        if len(coordinates) < 6 or len(coordinates) % 2:
            malformed += 1
            continue
        polygons.append({
            "class_id": class_id,
            "points_normalized": [coordinates[i:i + 2] for i in range(0, len(coordinates), 2)],
            "line_number": line_number,
        })
    return polygons, malformed


point_zip = Path(CFG["point_zip"])
qualified_path = Path(CFG["qualified_frames"])
v6_root = Path(CFG["v6_root"])
seg_yaml = Path(CFG["seg_yaml"])
seg_root = Path(CFG["seg_root"])
raw_mask_root = Path(CFG["raw_mask_root"])

evidence_paths = [
    point_zip,
    qualified_path,
    v6_root / "train.txt",
    v6_root / "val.txt",
    v6_root / "data.yaml",
    Path(CFG["point_build_script"]),
    Path(CFG["point_convert_script"]),
    seg_yaml,
    Path(CFG["mask_build_script"]),
]
source_evidence = {str(path): file_evidence(path) for path in evidence_paths}

qualified = json.loads(qualified_path.read_text(encoding="utf-8-sig"))
qualified_by_stem = collections.defaultdict(list)
for item in qualified:
    qualified_by_stem[Path(item.get("local_path", "")).stem].append(item)

train_paths = [line.strip() for line in (v6_root / "train.txt").read_text().splitlines() if line.strip()]
valid_paths = [line.strip() for line in (v6_root / "val.txt").read_text().splitlines() if line.strip()]
train_occurrences = collections.Counter(Path(path).stem for path in train_paths)
valid_occurrences = collections.Counter(Path(path).stem for path in valid_paths)

point_records = []
zip_name_set = set()
with zipfile.ZipFile(point_zip) as archive:
    infos = {item.filename: item for item in archive.infolist() if not item.is_dir()}
    zip_name_set = set(infos)
    json_members = sorted(name for name in infos if name.lower().endswith(".json"))
    for member in json_members:
        stem = Path(member).stem
        raw = archive.read(member)
        annotation = read_json_bytes(raw, "%s:%s" % (point_zip, member))
        image_member = None
        base = str(Path(member).with_suffix(""))
        for suffix in (".jpg", ".jpeg", ".png", ".JPG", ".PNG"):
            if base + suffix in infos:
                image_member = base + suffix
                break
        image_info = infos.get(image_member) if image_member else None
        image_sha256 = hashlib.sha256(archive.read(image_member)).hexdigest() if image_member else None
        qualified_matches = qualified_by_stem.get(stem, [])
        qualified_item = qualified_matches[0] if len(qualified_matches) == 1 else None
        if stem in train_occurrences and stem in valid_occurrences:
            exposure = "legacy_train_and_validation"
        elif stem in train_occurrences:
            exposure = "legacy_train"
        elif stem in valid_occurrences:
            exposure = "legacy_validation_selection"
        else:
            exposure = "not_found_in_legacy_v6_lists"
        retained_shapes = []
        for shape in annotation.get("shapes") or []:
            label = str(shape.get("label", "")).strip().lower()
            if label not in ("cube", "center", "vertex"):
                continue
            retained_shapes.append({
                "label": label,
                "shape_type": shape.get("shape_type"),
                "points": shape.get("points") or [],
                "group_id": shape.get("group_id"),
            })
        point_records.append({
            "sample_id": stem,
            "annotation": {
                "imageWidth": annotation.get("imageWidth"),
                "imageHeight": annotation.get("imageHeight"),
                "imagePath": annotation.get("imagePath"),
                "shapes": retained_shapes,
            },
            "annotation_member": member,
            "annotation_sha256": hashlib.sha256(raw).hexdigest(),
            "image_member": image_member,
            "image_zip_crc32": ("%08x" % image_info.CRC) if image_info else None,
            "image_size_bytes": image_info.file_size if image_info else None,
            "image_sha256": image_sha256,
            "qualified_match_count": len(qualified_matches),
            "source_frame": qualified_item,
            "teacher_exposure": exposure,
            "legacy_train_occurrences": train_occurrences.get(stem, 0),
            "legacy_validation_occurrences": valid_occurrences.get(stem, 0),
        })

all_v6_paths = sorted(set(train_paths + valid_paths))
legacy_records = []
for image_name in all_v6_paths:
    image_path = Path(image_name)
    stem = image_path.stem
    if not stem.startswith("real_"):
        continue
    label_path = Path(str(image_path).replace("/images/", "/labels/")).with_suffix(".txt")
    rows, malformed = parse_yolo_detection(label_path)
    if stem in train_occurrences and stem in valid_occurrences:
        exposure = "legacy_train_and_validation"
    elif stem in train_occurrences:
        exposure = "legacy_train"
    else:
        exposure = "legacy_validation_selection"
    legacy_records.append({
        "sample_id": "legacy452:" + stem,
        "legacy_stem": stem,
        "image": {
            "storage": "remote_file",
            "path": str(image_path),
            "size_bytes": image_path.stat().st_size if image_path.is_file() else None,
            "exists": image_path.is_file(),
        },
        "label_path": str(label_path),
        "label_sha256": sha256_file(label_path) if label_path.is_file() else None,
        "rows": rows,
        "malformed_row_count": malformed,
        "teacher_exposure": exposure,
        "legacy_train_occurrences": train_occurrences.get(stem, 0),
        "legacy_validation_occurrences": valid_occurrences.get(stem, 0),
    })

segmentation_records = []
seg_tree_digest = hashlib.sha256()
for legacy_split, directory_name in (("legacy_train", "train"), ("legacy_validation_selection", "valid")):
    label_dir = seg_root / directory_name / "labels"
    image_dir = seg_root / directory_name / "images"
    for label_path in sorted(label_dir.glob("*.txt")):
        raw = label_path.read_bytes()
        label_sha = hashlib.sha256(raw).hexdigest()
        rel = str(label_path.relative_to(seg_root))
        seg_tree_digest.update(rel.encode("utf-8"))
        seg_tree_digest.update(b"\0")
        seg_tree_digest.update(label_sha.encode("ascii"))
        seg_tree_digest.update(b"\n")
        polygons, malformed = parse_yolo_segmentation(label_path)
        image_path = image_for_label(label_path, image_dir)
        stem = label_path.stem
        augmentation_match = re.search(r"_aug([0-9]+)$", stem, re.I)
        segmentation_records.append({
            "sample_id": "edition3:" + directory_name + ":" + stem,
            "source_group": segmentation_group(stem),
            "stem": stem,
            "image": {
                "storage": "remote_file",
                "path": str(image_path) if image_path else None,
                "exists": bool(image_path),
                "size_bytes": image_path.stat().st_size if image_path else None,
            },
            "label_path": str(label_path),
            "label_sha256": label_sha,
            "polygons": polygons,
            "malformed_row_count": malformed,
            "legacy_split": legacy_split,
            "teacher_seen": True,
            "blind_eligible": False,
            "provenance_class": provenance_class(stem),
            "augmentation_index": int(augmentation_match.group(1)) if augmentation_match else None,
        })

raw_mask_records = []
raw_mask_tree_digest = hashlib.sha256()
for json_path in sorted(raw_mask_root.glob("*/*.json")):
    raw = json_path.read_bytes()
    annotation_sha = hashlib.sha256(raw).hexdigest()
    rel = str(json_path.relative_to(raw_mask_root))
    raw_mask_tree_digest.update(rel.encode("utf-8"))
    raw_mask_tree_digest.update(b"\0")
    raw_mask_tree_digest.update(annotation_sha.encode("ascii"))
    raw_mask_tree_digest.update(b"\n")
    annotation = read_json_bytes(raw, json_path)
    image_path = json_path.parent / str(annotation.get("imagePath") or "")
    if not image_path.is_file():
        image_path = None
        for suffix in (".jpg", ".jpeg", ".png", ".bmp", ".JPG", ".PNG"):
            candidate = json_path.with_suffix(suffix)
            if candidate.is_file():
                image_path = candidate
                break
    polygons = []
    ignored_shapes = collections.Counter()
    for index, shape in enumerate(annotation.get("shapes") or []):
        if shape.get("shape_type") != "polygon":
            ignored_shapes[str(shape.get("shape_type"))] += 1
            continue
        label = str(shape.get("label", "cube"))
        if label != "cube" and not label.isdigit():
            ignored_shapes["label:" + label] += 1
            continue
        points = shape.get("points") or []
        if len(points) < 3:
            ignored_shapes["polygon_lt_3"] += 1
            continue
        polygons.append({
            "class_id": 0 if label == "cube" else int(label),
            "points_original_px": [[float(x), float(y)] for x, y in points],
            "shape_index": index,
        })
    source_group = json_path.parent.name + "_" + json_path.stem
    raw_mask_records.append({
        "sample_id": "raw-mask:" + source_group,
        "source_group": source_group,
        "source_collection": json_path.parent.name,
        "image_width": annotation.get("imageWidth"),
        "image_height": annotation.get("imageHeight"),
        "image": {
            "storage": "remote_file",
            "path": str(image_path) if image_path else None,
            "exists": bool(image_path),
            "size_bytes": image_path.stat().st_size if image_path else None,
            "sha256": sha256_file(image_path) if image_path else None,
        },
        "annotation_path": str(json_path),
        "annotation_sha256": annotation_sha,
        "polygons": polygons,
        "ignored_shapes": dict(sorted(ignored_shapes.items())),
        "provenance_class": "known_human",
        "teacher_seen": True,
        "blind_eligible": False,
    })

source_evidence["segmentation_label_tree"] = {
    "path": str(seg_root),
    "sha256": seg_tree_digest.hexdigest(),
    "algorithm": "sha256(sorted(relative_label_path + NUL + label_sha256 + LF))",
    "label_count": len(segmentation_records),
}
source_evidence["raw_mask_labelme_tree"] = {
    "path": str(raw_mask_root),
    "sha256": raw_mask_tree_digest.hexdigest(),
    "algorithm": "sha256(sorted(relative_json_path + NUL + json_sha256 + LF))",
    "json_count": len(raw_mask_records),
}

result = {
    "remote_host": CFG["remote_host"],
    "point_zip": str(point_zip),
    "point_records": point_records,
    "legacy_records": legacy_records,
    "qualified_frame_count": len(qualified),
    "qualified_unique_stem_count": len(qualified_by_stem),
    "v6": {
        "train_line_count": len(train_paths),
        "train_unique_count": len(set(train_paths)),
        "validation_line_count": len(valid_paths),
        "validation_unique_count": len(set(valid_paths)),
        "synthetic_train_unique_count": len({p for p in train_paths if "/synth_train/" in p}),
        "real_train_unique_count": len({p for p in train_paths if "/real_train/" in p}),
        "real_validation_unique_count": len({p for p in valid_paths if "/real_val/" in p}),
    },
    "segmentation_records": segmentation_records,
    "raw_mask_records": raw_mask_records,
    "source_evidence": source_evidence,
}
print(json.dumps(result, ensure_ascii=False, separators=(",", ":")))
'''


REMOTE_PATHS = {
    "point_zip": "/alma2/GodsEye_YOLOp2_real/real.zip",
    "qualified_frames": "/alma2/scraped_cube_frames/qualified_frames.json",
    "v6_root": "/alma2/YOLO_Dataset_v6_real_mix",
    "point_build_script": "/home/AI_code/GodsEye_v1/dataset_tools/build_v6_dataset.py",
    "point_convert_script": "/home/AI_code/GodsEye_v1/dataset_tools/convert_labelme_to_yolo.py",
    "seg_yaml": "/home/AI_code/Tiancheng_Yang/data/YOLO_segmentation2/data_edition3_split.yaml",
    "seg_root": "/home/AI_code/Tiancheng_Yang/data/YOLO_segmentation2/edition3_split",
    "mask_build_script": "/home/AI_code/Tiancheng_Yang/data/YOLO_segmentation2/build_train_edition3.py",
    "raw_mask_root": "/home/AI_code/Tiancheng_Yang/real_A+B_annotated",
}


def _write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def _write_jsonl(path: Path, records: Iterable[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="\n") as stream:
        for record in records:
            stream.write(json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n")
    os.replace(temporary, path)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _collect_remote(host: str, timeout: int) -> dict[str, Any]:
    config = {**REMOTE_PATHS, "remote_host": host}
    program = REMOTE_INVENTORY_PROGRAM.replace(
        "__CONFIG_JSON__", repr(json.dumps(config, ensure_ascii=False))
    )
    completed = subprocess.run(
        ["ssh", "-o", "BatchMode=yes", host, "python3", "-"],
        input=program,
        text=True,
        encoding="utf-8",
        capture_output=True,
        timeout=timeout,
        check=False,
    )
    if completed.returncode:
        raise RuntimeError(
            f"remote inventory failed with exit {completed.returncode}:\n{completed.stderr[-4000:]}"
        )
    try:
        return json.loads(completed.stdout)
    except json.JSONDecodeError as exc:
        raise RuntimeError(
            f"remote inventory returned invalid JSON: {exc}; stderr={completed.stderr[-2000:]!r}"
        ) from exc


def _point_completeness(parsed: Mapping[str, Any], instance_id: int) -> dict[str, Any]:
    complete: dict[str, bool] = {}
    for kind in ("vertex", "center"):
        blockers = [
            point for point in parsed["points"]
            if point["kind"] == kind
            and point["instance_id"] is None
            and (
                not point["candidate_cube_ids"]
                or instance_id in point["candidate_cube_ids"]
            )
        ]
        complete[kind] = not blockers
    return {
        **complete,
        "basis": "labelme_visible-point task assumed complete; unresolved ownership makes the affected class incomplete",
        "independently_verified": False,
    }


def _build_point_records(
    inventory: Mapping[str, Any], development_fraction: float, seed: int
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, str]]:
    preliminary = []
    for raw in inventory["point_records"]:
        parsed = parse_labelme_points(raw["annotation"], sample_id=raw["sample_id"])
        frame = raw.get("source_frame") or {}
        preliminary.append({
            **parsed,
            "schema_version": SCHEMA_VERSION,
            "source_dataset": "GodsEye_YOLOp2_real/real.zip",
            "supervision_quality": "raw_manual_labelme_point",
            "image": {
                "storage": "remote_zip",
                "host": inventory["remote_host"],
                "zip_path": inventory["point_zip"],
                "member": raw.get("image_member"),
                "size_bytes": raw.get("image_size_bytes"),
                "zip_crc32": raw.get("image_zip_crc32"),
                "sha256": raw.get("image_sha256"),
            },
            "annotation": {
                "storage": "remote_zip",
                "host": inventory["remote_host"],
                "zip_path": inventory["point_zip"],
                "member": raw["annotation_member"],
                "sha256": raw["annotation_sha256"],
            },
            "video_id": frame.get("video_id"),
            "frame_idx": frame.get("frame_idx"),
            "timestamp_sec": frame.get("timestamp_sec"),
            "qualified_source_path": frame.get("local_path"),
            "qualified_match_count": raw["qualified_match_count"],
            "teacher_exposure": raw["teacher_exposure"],
            "legacy_train_occurrences": raw["legacy_train_occurrences"],
            "legacy_validation_occurrences": raw["legacy_validation_occurrences"],
            "blind_eligible": False,
            "blind_ineligibility_reason": "source was used by the legacy point teacher",
            "mask": {
                "available": False,
                "reason": "no identity-safe join to the separate mask corpus was established",
            },
        })
    group_splits = assign_group_splits(
        preliminary,
        group_key="video_id",
        development_fraction=development_fraction,
        seed=seed,
    )
    for record in preliminary:
        video_id = record.get("video_id")
        record["split"] = group_splits.get(str(video_id), "train")
        record["split_basis"] = (
            "deterministic_video_group"
            if video_id not in (None, "", "UNKNOWN")
            else "unknown_group_forced_training"
        )
        record["point_completeness_by_instance"] = {
            str(cube["instance_id"]): _point_completeness(record, cube["instance_id"])
            for cube in record["cube_instances"]
        }
        unresolved_kinds = {
            point["kind"] for point in record["points"] if point["instance_id"] is None
        }
        record["point_completeness"] = {
            "vertex": "vertex" not in unresolved_kinds,
            "center": "center" not in unresolved_kinds,
            "basis": "raw LabelMe visible-point task; any unresolved instance ownership disables negative supervision for that class",
            "independently_verified": False,
        }

    legacy = []
    class_names = {0: "cube", 1: "center", 2: "vertex"}
    for raw in inventory["legacy_records"]:
        cube_instances = []
        points = []
        for row in raw["rows"]:
            class_id = row["class_id"]
            x, y, width, height = row["xywh_normalized"]
            if class_id == 0:
                cube_instances.append({
                    "instance_id": len(cube_instances),
                    "bbox_xywh_normalized": [x, y, width, height],
                    "group_id": None,
                })
            else:
                points.append({
                    "kind": class_names[class_id],
                    "xy_normalized": [x, y],
                    "xy_original_px": None,
                    "instance_id": None,
                    "instance_assignment": "unknown_legacy_source",
                    "annotation_source": "legacy_yolo_box_center",
                    "annotation_sigma_px": None,
                    "encoded_box_wh_normalized_ignored": [width, height],
                })
        legacy.append({
            "schema_version": SCHEMA_VERSION,
            "sample_id": raw["sample_id"],
            "source_dataset": "legacy_452_unknown_source",
            "supervision_quality": "legacy_yolo_box_only",
            "supervision_detail": "point coordinates are box centers with unknown source grouping",
            "image": {**raw["image"], "host": inventory["remote_host"]},
            "annotation": {
                "storage": "remote_file",
                "host": inventory["remote_host"],
                "path": raw["label_path"],
                "sha256": raw["label_sha256"],
                "malformed_row_count": raw["malformed_row_count"],
            },
            "image_width": None,
            "image_height": None,
            "cube_instances": cube_instances,
            "points": points,
            "video_id": None,
            "split": "train",
            "split_basis": "unknown_source_forced_training",
            "teacher_exposure": raw["teacher_exposure"],
            "legacy_train_occurrences": raw["legacy_train_occurrences"],
            "legacy_validation_occurrences": raw["legacy_validation_occurrences"],
            "blind_eligible": False,
            "blind_ineligibility_reason": "unknown source identity and legacy teacher exposure",
            "localization_contract": "YOLO box center retained; fixed box extent is not uncertainty",
            "point_completeness_by_instance": {},
            "point_completeness": {"vertex": False, "center": False, "basis": "unknown legacy completeness"},
            "mask": {"available": False, "reason": "no provenance-safe identity join"},
        })
    return preliminary, legacy, group_splits


def _build_mask_records(
    inventory: Mapping[str, Any], development_fraction: float, seed: int
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    edition3 = [dict(record, schema_version=SCHEMA_VERSION) for record in inventory["segmentation_records"]]
    exposure_by_group: dict[str, set[str]] = defaultdict(set)
    for record in edition3:
        exposure_by_group[record["source_group"]].add(record["legacy_split"])

    raw_masks = [dict(record, schema_version=SCHEMA_VERSION) for record in inventory["raw_mask_records"]]
    for record in raw_masks:
        group = record["source_group"]
        record["split"] = "identity_join_required"
        record["split_basis"] = "must inherit video-group split after exact image-byte join"
        record["teacher_exposure"] = sorted(exposure_by_group.get(group, set()))
        record["mask_supervision"] = "human_labelme_polygon"
        record["point_supervision_available"] = False
        width = float(record.get("image_width") or 0)
        height = float(record.get("image_height") or 0)
        valid_dimensions = width > 0 and height > 0
        record["supervision_quality"] = "raw_human_labelme_mask"
        record["points"] = []
        record["cube_instances"] = []
        record["point_completeness"] = {
            "vertex": False,
            "center": False,
            "basis": "mask-only sample; point state is unknown",
        }
        normalized_polygons = [
            [[x / width, y / height] for x, y in polygon["points_original_px"]]
            for polygon in record["polygons"]
        ] if valid_dimensions else []
        out_of_image_value_count = sum(
            value < 0.0 or value > 1.0
            for polygon in normalized_polygons for xy in polygon for value in xy
        )
        record["mask"] = {
            "available": bool(record["polygons"]) and valid_dimensions,
            "polygons_xy_normalized": [
                [[min(1.0, max(0.0, x)), min(1.0, max(0.0, y))] for x, y in polygon]
                for polygon in normalized_polygons
            ],
            "supervision_weight": 1.0,
            "provenance_class": record["provenance_class"],
            "annotation_source": "human_labelme_polygon",
            "teacher_seen": True,
            "out_of_image_coordinate_value_count": out_of_image_value_count,
            "coordinate_policy": "clip training coordinates to [0,1]; preserve original pixel polygons at top level",
        }

    edition3_audit_rows = [
        {**record, "split": record["legacy_split"], "video_id": record["source_group"]}
        for record in edition3
    ]
    split_audit = audit_split_leakage(
        edition3_audit_rows, split_key="split", group_key="video_id"
    )
    exact_by_split: dict[str, set[str]] = defaultdict(set)
    for record in edition3:
        exact_by_split[record["legacy_split"]].add(record["stem"])
    exact_overlap = sorted(
        exact_by_split["legacy_train"] & exact_by_split["legacy_validation_selection"]
    )
    mask_audit = {
        "legacy_edition3": {
            **split_audit,
            "exact_stem_overlap_count": len(exact_overlap),
            "exact_stem_overlap": exact_overlap,
            "configured_test_equals_validation": True,
            "independent_blind_test_exists": False,
            "interpretation": "legacy valid/test cannot be used as independent blind evidence",
        },
        "raw_human_masks": {
            "record_count": len(raw_masks),
            "standalone_split_allowed": False,
            "reason": "possible identity with point images must be resolved by exact image SHA-256",
        },
    }
    return raw_masks, edition3, mask_audit


def _join_point_masks(
    raw_points: list[dict[str, Any]], raw_masks: list[dict[str, Any]]
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    """Join modalities only when the original encoded image bytes match uniquely."""
    points_by_hash: dict[str, list[dict[str, Any]]] = defaultdict(list)
    masks_by_hash: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for record in raw_points:
        digest = record.get("image", {}).get("sha256")
        if digest:
            points_by_hash[str(digest)].append(record)
    for record in raw_masks:
        digest = record.get("image", {}).get("sha256")
        if digest:
            masks_by_hash[str(digest)].append(record)

    unified_by_point_id: dict[str, dict[str, Any]] = {}
    mask_inventory = []
    excluded = []
    dimension_mismatches = []
    ambiguous_hashes = sorted(
        digest for digest in set(points_by_hash) | set(masks_by_hash)
        if len(points_by_hash.get(digest, [])) > 1 or len(masks_by_hash.get(digest, [])) > 1
    )
    for raw_mask in raw_masks:
        mask_record = copy.deepcopy(raw_mask)
        digest = mask_record.get("image", {}).get("sha256")
        point_candidates = points_by_hash.get(str(digest), []) if digest else []
        mask_candidates = masks_by_hash.get(str(digest), []) if digest else []
        if len(point_candidates) != 1 or len(mask_candidates) != 1:
            reason = (
                "missing_image_sha256" if not digest
                else "no_point_image_hash_match" if not point_candidates
                else "non_unique_image_hash_match"
            )
            mask_record["identity_join"] = {"status": "excluded", "reason": reason}
            mask_record["split"] = "excluded"
            mask_record["split_basis"] = "not eligible for first training"
            excluded.append(mask_record)
            mask_inventory.append(mask_record)
            continue
        point = point_candidates[0]
        dimensions_match = (
            int(point.get("image_width") or 0) == int(mask_record.get("image_width") or 0)
            and int(point.get("image_height") or 0) == int(mask_record.get("image_height") or 0)
        )
        if not dimensions_match:
            dimension_mismatches.append({
                "point_sample_id": point["sample_id"],
                "mask_sample_id": mask_record["sample_id"],
                "sha256": digest,
            })
            mask_record["identity_join"] = {
                "status": "excluded", "reason": "same_bytes_but_annotation_dimensions_disagree"
            }
            mask_record["split"] = "excluded"
            mask_record["split_basis"] = "not eligible for first training"
            excluded.append(mask_record)
            mask_inventory.append(mask_record)
            continue

        merged = copy.deepcopy(point)
        merged["mask"] = {
            **mask_record["mask"],
            "identity_join_method": "sha256_exact_original_encoded_image_bytes",
            "image_sha256": digest,
            "source_sample_id": mask_record["sample_id"],
            "source_group": mask_record["source_group"],
            "annotation": {
                "host": mask_record["image"].get("host", point["image"].get("host")),
                "path": mask_record["annotation_path"],
                "sha256": mask_record["annotation_sha256"],
            },
        }
        merged["data_modalities"] = ["points", "mask"]
        merged["unified_identity"] = {
            "method": "sha256_exact_original_encoded_image_bytes",
            "sha256": digest,
            "point_sample_id": point["sample_id"],
            "mask_sample_id": mask_record["sample_id"],
        }
        unified_by_point_id[point["sample_id"]] = merged
        mask_record["identity_join"] = {
            "status": "joined_to_point_record",
            "method": "sha256_exact_original_encoded_image_bytes",
            "point_sample_id": point["sample_id"],
            "sha256": digest,
        }
        mask_record["split"] = point["split"]
        mask_record["split_basis"] = "inherited_exactly_from_point_video_group"
        mask_record["standalone_training_allowed"] = False
        mask_record["standalone_training_reason"] = "mask supervision is already present in unified record"
        mask_inventory.append(mask_record)

    unified = []
    point_without_mask = []
    for point in raw_points:
        merged = unified_by_point_id.get(point["sample_id"])
        if merged is None:
            merged = copy.deepcopy(point)
            merged["data_modalities"] = ["points"]
            point_without_mask.append(point["sample_id"])
        unified.append(merged)
    audit = {
        "join_method": "sha256_exact_original_encoded_image_bytes",
        "point_record_count": len(raw_points),
        "mask_record_count": len(raw_masks),
        "unified_record_count": len(unified),
        "joined_point_mask_count": len(unified_by_point_id),
        "point_without_mask_count": len(point_without_mask),
        "point_without_mask": point_without_mask,
        "excluded_mask_count": len(excluded),
        "ambiguous_hash_count": len(ambiguous_hashes),
        "ambiguous_hashes": ambiguous_hashes,
        "dimension_mismatch_count": len(dimension_mismatches),
        "dimension_mismatches": dimension_mismatches,
        "standalone_mask_training_record_count": 0,
        "cross_modality_split_inheritance_enforced": True,
    }
    return unified, mask_inventory, excluded, audit


def _representatives(records: list[dict[str, Any]], count: int, seed: int) -> list[dict[str, Any]]:
    chosen = []
    seen_groups: set[str] = set()
    ranked = sorted(
        records,
        key=lambda item: hashlib.sha256(
            f"{seed}:{item.get('video_id')}:{item['sample_id']}".encode("utf-8")
        ).hexdigest(),
    )
    for record in ranked:
        group = str(record.get("video_id") or "UNKNOWN")
        if group in seen_groups:
            continue
        seen_groups.add(group)
        chosen.append({
            "sample_id": record["sample_id"],
            "video_id": record.get("video_id"),
            "split": record["split"],
            "image": record["image"],
            "annotation": record["annotation"],
            "selection": "seeded_hash_one_per_video",
        })
        if len(chosen) >= count:
            break
    return chosen


def _counter(records: Iterable[Mapping[str, Any]], key: str) -> dict[str, int]:
    return dict(sorted(Counter(str(record.get(key)) for record in records).items()))


def build_outputs(
    inventory: Mapping[str, Any], output: Path, development_fraction: float, seed: int,
    representative_count: int,
) -> dict[str, Any]:
    raw_points, legacy_points, group_splits = _build_point_records(
        inventory, development_fraction, seed
    )
    raw_masks, edition3_masks, mask_audit = _build_mask_records(
        inventory, development_fraction, seed
    )
    unified, mask_identity_inventory, excluded_masks, identity_audit = _join_point_masks(
        raw_points, raw_masks
    )
    combined_points = [*raw_points, *legacy_points]
    point_audit = audit_split_leakage(
        raw_points, split_key="split", group_key="video_id"
    )
    missing_video = [record["sample_id"] for record in raw_points if not record.get("video_id")]
    bad_zip_pairs = [record["sample_id"] for record in raw_points if not record["image"].get("member")]
    ambiguous_points = sum(
        point["instance_id"] is None
        for record in raw_points for point in record["points"]
    )
    unique_points = sum(
        point["instance_id"] is not None
        for record in raw_points for point in record["points"]
    )
    no_cube_records = [record["sample_id"] for record in raw_points if not record["cube_instances"]]
    multi_cube_records = [record["sample_id"] for record in raw_points if len(record["cube_instances"]) > 1]
    no_polygon_masks = [record["sample_id"] for record in raw_masks if not record["polygons"]]
    missing_mask_images = [record["sample_id"] for record in raw_masks if not record["image"]["exists"]]
    masks_with_clipped_coordinates = [
        record["sample_id"] for record in raw_masks
        if record["mask"]["out_of_image_coordinate_value_count"]
    ]
    clipped_mask_coordinate_value_count = sum(
        record["mask"]["out_of_image_coordinate_value_count"] for record in raw_masks
    )
    completeness_counts = Counter(
        (
            bool(record["point_completeness"]["vertex"]),
            bool(record["point_completeness"]["center"]),
        )
        for record in raw_points
    )

    summary = {
        "schema_version": SCHEMA_VERSION,
        "generated_by": "tools/prepare_cube_point_dataset.py",
        "remote_host": inventory["remote_host"],
        "split_policy": {
            "seed": seed,
            "development_fraction_target": development_fraction,
            "point_group": "video_id",
            "mask_group": "inherits matched point video_id after exact image SHA-256 join",
            "unknown_point_source_policy": "train only",
            "test_split_created": False,
        },
        "point_dataset": {
            "raw_labelme_record_count": len(raw_points),
            "legacy_unknown_record_count": len(legacy_points),
            "combined_record_count": len(combined_points),
            "raw_split_counts": _counter(raw_points, "split"),
            "raw_video_group_count": len(group_splits),
            "unique_instance_assigned_point_count": unique_points,
            "unresolved_instance_point_count": ambiguous_points,
            "multi_cube_record_count": len(multi_cube_records),
            "record_without_cube_count": len(no_cube_records),
            "missing_video_mapping_count": len(missing_video),
            "missing_zip_image_pair_count": len(bad_zip_pairs),
            "point_completeness_counts": {
                f"vertex_{vertex}_center_{center}": count
                for (vertex, center), count in sorted(completeness_counts.items())
            },
            "legacy_localization_warning": "fixed point box width/height is an encoding artifact, not variance",
        },
        "mask_dataset": {
            "raw_human_labelme_record_count": len(raw_masks),
            "joined_to_point_record_count": identity_audit["joined_point_mask_count"],
            "excluded_standalone_mask_count": len(excluded_masks),
            "joined_inherited_split_counts": _counter(
                (record for record in mask_identity_inventory if record["split"] in ("train", "development")),
                "split",
            ),
            "approved_additional_mask_only_record_count": 0,
            "edition3_inventory_record_count": len(edition3_masks),
            "edition3_legacy_split_counts": _counter(edition3_masks, "legacy_split"),
            "edition3_provenance_counts": _counter(edition3_masks, "provenance_class"),
            "raw_record_without_polygon_count": len(no_polygon_masks),
            "raw_missing_image_count": len(missing_mask_images),
            "raw_record_with_clipped_coordinate_count": len(masks_with_clipped_coordinates),
            "raw_clipped_coordinate_value_count": clipped_mask_coordinate_value_count,
            "configured_test_equals_validation": True,
        },
        "legacy_v6": inventory["v6"],
        "acceptance_claims": {
            "independent_blind_test_available": False,
            "reason": "all located labels are training/development sources already exposed to legacy teachers",
        },
        "training_entrypoint": {
            "manifest": "unified_manifest.jsonl",
            "additional_mask_manifest": "mask_manifest.jsonl",
            "additional_mask_manifest_record_count": 0,
            "warning": "do not concatenate raw_mask_identity_inventory.jsonl; those images are already joined",
        },
    }
    leakage = {
        "point_new_group_split": point_audit,
        "mask": mask_audit,
        "cross_modality_identity_join": identity_audit,
        "unified_group_split": audit_split_leakage(
            unified, split_key="split", group_key="video_id"
        ),
        "unresolved": {
            "raw_point_samples_without_video_id": missing_video,
            "raw_point_samples_without_zip_image": bad_zip_pairs,
            "raw_point_samples_without_cube": no_cube_records,
            "raw_mask_samples_without_polygon": no_polygon_masks,
            "raw_mask_samples_without_image": missing_mask_images,
            "raw_mask_samples_with_clipped_coordinates": masks_with_clipped_coordinates,
        },
    }

    _write_jsonl(output / "point_manifest.jsonl", combined_points)
    _write_jsonl(output / "raw_point_manifest.jsonl", raw_points)
    _write_jsonl(output / "legacy_452_manifest.jsonl", legacy_points)
    _write_jsonl(output / "unified_manifest.jsonl", unified)
    _write_json(output / "point_group_split.json", {
        "schema_version": SCHEMA_VERSION,
        "seed": seed,
        "development_fraction_target": development_fraction,
        "group_key": "video_id",
        "assignments": group_splits,
    })
    # Intentionally empty: every identity-safe raw mask is already attached to
    # its point record.  Passing this file to the trainer cannot duplicate the
    # same image across modalities or split boundaries.
    _write_jsonl(output / "mask_manifest.jsonl", [])
    _write_jsonl(output / "raw_mask_identity_inventory.jsonl", mask_identity_inventory)
    _write_jsonl(output / "excluded_mask_manifest.jsonl", excluded_masks)
    _write_jsonl(output / "mask_edition3_inventory.jsonl", edition3_masks)
    _write_json(output / "leakage_audit.json", leakage)
    _write_json(output / "source_evidence.json", inventory["source_evidence"])
    _write_json(output / "representative_samples.json", {
        "schema_version": SCHEMA_VERSION,
        "images_materialized": False,
        "records": _representatives(raw_points, representative_count, seed),
    })
    _write_json(output / "dataset_summary.json", summary)

    readme = f"""# Cube perception real-data manifest

Generated by `tools/prepare_cube_point_dataset.py`.

- Training entry: `unified_manifest.jsonl` ({len(unified)} records).
- Raw point records: {len(raw_points)} LabelMe JSON/image pairs in a SHA-256-pinned remote ZIP.
- Legacy point records: {len(legacy_points)} samples with unknown source identity, forced to audit/training-only storage.
- Raw human mask records: {len(raw_masks)}; exact byte identity joined {identity_audit['joined_point_mask_count']} to point records.
- Additional approved mask-only records: 0 (`mask_manifest.jsonl` is intentionally empty).
- Legacy edition3 mask inventory: {len(edition3_masks)} records, retained only for provenance/leakage audit.
- Point and mask split: deterministic by point `video_id`; no video may cross train/development.
- No test split is created. Located data is not independent blind evidence.

Use `unified_manifest.jsonl` for the first bounded training run. Do not concatenate
`raw_mask_identity_inventory.jsonl`: its masks are already attached to the exact
same image records after SHA-256 comparison. Unmatched or non-unique identities
are isolated in `excluded_mask_manifest.jsonl`.

Point coordinates are the original manual LabelMe coordinates. Legacy fixed-size
YOLO point boxes are retained only for provenance; their width/height must never
be treated as point extent or annotation variance. Images stay on
`{inventory['remote_host']}`; records carry their remote ZIP member or file path.
`representative_samples.json` is a deterministic transfer list and does not imply
that image bytes were copied.
"""
    (output / "README.md").write_text(readme, encoding="utf-8")

    products = {}
    for path in sorted(output.iterdir()):
        if path.is_file() and path.name != "manifest_of_manifests.json":
            products[path.name] = {"size_bytes": path.stat().st_size, "sha256": _sha256(path)}
    _write_json(output / "manifest_of_manifests.json", {
        "schema_version": SCHEMA_VERSION,
        "products": products,
    })
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="workstation_2_ai_code")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--development-fraction", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=20260911)
    parser.add_argument("--representatives", type=int, default=12)
    parser.add_argument("--timeout", type=int, default=900)
    parser.add_argument(
        "--from-snapshot", type=Path,
        help="Regenerate outputs from a previously saved remote_inventory_snapshot.json without SSH.",
    )
    parser.add_argument(
        "--keep-snapshot", action="store_true",
        help="Keep the potentially large raw remote inventory beside the normalized manifests.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if not 0.0 < args.development_fraction < 1.0:
        raise SystemExit("--development-fraction must be in (0,1)")
    if args.representatives < 0:
        raise SystemExit("--representatives must be non-negative")
    args.output.mkdir(parents=True, exist_ok=True)
    if args.from_snapshot:
        inventory = json.loads(args.from_snapshot.read_text(encoding="utf-8"))
    else:
        inventory = _collect_remote(args.host, args.timeout)
    if args.keep_snapshot:
        _write_json(args.output / "remote_inventory_snapshot.json", inventory)
    summary = build_outputs(
        inventory,
        args.output,
        args.development_fraction,
        args.seed,
        args.representatives,
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
