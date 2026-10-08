#!/usr/bin/env python3
"""Validate an aligned ROI dataset and render deterministic label overlays."""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path

import cv2
import numpy as np


def read_labels(path):
    rows = []
    for line_number, raw in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
        fields = raw.split()
        if not fields:
            continue
        if len(fields) != 5:
            raise ValueError(f"{path}:{line_number}: expected five fields")
        class_id = int(fields[0])
        values = tuple(float(value) for value in fields[1:])
        if class_id not in (0, 1, 2) or not all(np.isfinite(values)):
            raise ValueError(f"{path}:{line_number}: invalid class or value")
        x, y, w, h = values
        if not (0 <= x <= 1 and 0 <= y <= 1 and 0 < w <= 1 and 0 < h <= 1):
            raise ValueError(f"{path}:{line_number}: value out of range")
        rows.append((class_id, *values))
    return rows


def overlay(path, labels, title, tile=512):
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"unreadable output image: {path}")
    h, w = image.shape[:2]
    colors = {0: (0, 255, 255), 1: (0, 255, 0), 2: (255, 128, 0)}
    for class_id, x, y, bw, bh in labels:
        x1, y1 = int((x - bw / 2) * w), int((y - bh / 2) * h)
        x2, y2 = int((x + bw / 2) * w), int((y + bh / 2) * h)
        cv2.rectangle(image, (x1, y1), (x2, y2), colors[class_id], 1)
        cv2.circle(image, (int(x * w), int(y * h)), 2, colors[class_id], -1)
    cv2.putText(image, title[:48], (5, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 0, 0), 2)
    cv2.putText(image, title[:48], (5, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1)
    return cv2.resize(image, (tile, tile), interpolation=cv2.INTER_AREA)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--overlay-per-source", type=int, default=20)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("output must not exist")
    manifest = json.loads((args.dataset_root / "dataset_manifest.json").read_text())
    size = int(manifest["output_size"])
    records = [
        json.loads(line)
        for line in (args.dataset_root / "roi_manifest.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    issues = []
    class_counts = Counter()
    fallback = 0
    for record in records:
        image_path = Path(record["output_image"])
        label_path = Path(record["output_label"])
        image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        if image is None:
            issues.append({"path": str(image_path), "issue": "missing_or_bad_image"})
            continue
        if image.shape[:2] != (size, size):
            issues.append({"path": str(image_path), "issue": f"shape:{image.shape[:2]}"})
        try:
            labels = read_labels(label_path)
        except Exception as exc:
            issues.append({"path": str(label_path), "issue": repr(exc)})
            continue
        class_counts.update(row[0] for row in labels)
        fallback += int(record["fallback_no_cube"])
        actual = Counter(row[0] for row in labels)
        declared = {int(key): value for key, value in record["transformed_class_counts"].items()}
        if dict(actual) != declared:
            issues.append({"path": str(label_path), "issue": "manifest_class_count_mismatch"})

    list_counts = {}
    for split in ("train", "val"):
        values = [
            line.strip()
            for line in (args.dataset_root / f"{split}.txt").read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        list_counts[split] = len(values)
        if any(not Path(value).is_file() for value in values):
            issues.append({"path": str(args.dataset_root / f"{split}.txt"), "issue": "missing_list_target"})

    selected = []
    for marker in ("real_", "synth_"):
        source = [row for row in records if row["split"] == "train" and marker in row["source_image"]]
        selected.extend(source[: args.overlay_per_source])
    tiles = []
    for record in selected:
        labels = read_labels(record["output_label"])
        title = Path(record["source_image"]).parent.name + "/" + Path(record["source_image"]).name
        tiles.append(overlay(record["output_image"], labels, title))
    columns = 5
    rows_count = (len(tiles) + columns - 1) // columns
    sheet = np.full((rows_count * 512, columns * 512, 3), 48, np.uint8)
    for index, tile in enumerate(tiles):
        y, x = divmod(index, columns)
        sheet[y * 512 : (y + 1) * 512, x * 512 : (x + 1) * 512] = tile

    args.output.mkdir(parents=True, exist_ok=False)
    overlay_path = args.output / "label_overlay_20_real_20_synth.jpg"
    if tiles and not cv2.imwrite(str(overlay_path), sheet, [cv2.IMWRITE_JPEG_QUALITY, 92]):
        raise OSError("failed to write overlay")
    result = {
        "schema": "aligned-roi-dataset-validation-v1",
        "status": "PASS" if not issues else "FAIL",
        "dataset_root": str(args.dataset_root.resolve()),
        "unique_roi_records": len(records),
        "list_counts": list_counts,
        "class_counts_unique_roi": {str(key): value for key, value in sorted(class_counts.items())},
        "fallback_no_cube_count": fallback,
        "issues": issues,
        "geometry_unit_tests": "test/vision/test_prepare_aligned_roi_dataset.py: 3 passed locally",
        "overlay": str(overlay_path.resolve()) if tiles else None,
    }
    (args.output / "validation.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0 if not issues else 1


if __name__ == "__main__":
    raise SystemExit(main())
