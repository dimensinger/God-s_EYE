#!/usr/bin/env python3
"""Build aligned square ROI images from the original three-class YOLO data."""
from __future__ import annotations

import argparse
from collections import Counter
import json
import math
from pathlib import Path

import cv2
import numpy as np

try:
    from tools.audit_aligned_point_dataset import iter_records, label_path, parse_simple_yaml
except ModuleNotFoundError:  # Direct execution from the tools directory.
    from audit_aligned_point_dataset import iter_records, label_path, parse_simple_yaml


def load_labels(path: Path):
    labels = []
    for line_number, raw in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        fields = raw.split()
        if not fields:
            continue
        if len(fields) != 5:
            raise ValueError(f"{path}:{line_number}: expected 5 fields")
        class_value = float(fields[0])
        if not class_value.is_integer():
            raise ValueError(f"{path}:{line_number}: nonintegral class")
        item = (int(class_value), *map(float, fields[1:]))
        if item[0] not in (0, 1, 2):
            raise ValueError(f"{path}:{line_number}: invalid class")
        labels.append(item)
    return labels


def absolute_xyxy(item, width, height):
    _, x, y, w, h = item
    center = np.asarray([x * width, y * height], dtype=np.float64)
    extent = np.asarray([w * width, h * height], dtype=np.float64)
    return np.r_[center - extent * 0.5, center + extent * 0.5]


def square_bounds(box, scale):
    box = np.asarray(box, dtype=np.float64)
    center = (box[:2] + box[2:]) * 0.5
    side = float(max(box[2] - box[0], box[3] - box[1]) * scale)
    low = np.floor(center - side * 0.5).astype(int)
    high = np.ceil(center + side * 0.5).astype(int)
    side_int = int(max(high - low))
    high = low + side_int
    return low, high


def crop_resize(image, low, high, size):
    h, w = image.shape[:2]
    crop = np.full((int(high[1] - low[1]), int(high[0] - low[0]), 3), 114, np.uint8)
    source_low = np.maximum(low, [0, 0])
    source_high = np.minimum(high, [w, h])
    target_low = source_low - low
    target_high = target_low + source_high - source_low
    if np.all(source_high > source_low):
        crop[target_low[1] : target_high[1], target_low[0] : target_high[0]] = image[
            source_low[1] : source_high[1], source_low[0] : source_high[0]
        ]
    return cv2.resize(crop, (size, size), interpolation=cv2.INTER_LINEAR)


def transform_labels(labels, width, height, low, high):
    crop_size = (high - low).astype(np.float64)
    output = []
    intersect_center_outside = 0
    for item in labels:
        box = absolute_xyxy(item, width, height)
        center = (box[:2] + box[2:]) * 0.5
        clipped_low = np.maximum(box[:2], low)
        clipped_high = np.minimum(box[2:], high)
        intersects = bool(np.all(clipped_high > clipped_low))
        center_inside = bool(np.all(center >= low) and np.all(center <= high))
        if intersects and not center_inside:
            intersect_center_outside += 1
        if not center_inside:
            continue
        clipped_low = np.maximum(box[:2], low)
        clipped_high = np.minimum(box[2:], high)
        if np.any(clipped_high <= clipped_low):
            continue
        relative_low = (clipped_low - low) / crop_size
        relative_high = (clipped_high - low) / crop_size
        relative_center = (relative_low + relative_high) * 0.5
        relative_extent = relative_high - relative_low
        values = [
            item[0],
            float(relative_center[0]),
            float(relative_center[1]),
            float(relative_extent[0]),
            float(relative_extent[1]),
        ]
        if not all(math.isfinite(value) for value in values[1:]):
            raise ValueError("nonfinite transformed target")
        output.append(values)
    return output, intersect_center_outside


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-yaml", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--scale", type=float, required=True)
    parser.add_argument("--size", type=int, required=True)
    parser.add_argument("--jpeg-quality", type=int, default=95)
    parser.add_argument("--max-unique-images", type=int)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("output must not exist")
    if not 1 < args.scale <= 2 or args.size < 32 or not 85 <= args.jpeg_quality <= 100:
        parser.error("invalid crop settings")

    config = parse_simple_yaml(args.data_yaml)
    root = Path(str(config["path"]))
    split_occurrences = {}
    split_unique = {}
    for split in ("train", "val"):
        list_path = root / str(config[split])
        rows = list(iter_records(list_path, root, split))
        counts = Counter(row["image"] for row in rows)
        split_occurrences[split] = counts
        split_unique[split] = sorted(counts)
        if args.max_unique_images is not None:
            split_unique[split] = split_unique[split][: args.max_unique_images]

    for split in ("train", "val"):
        (args.output / split / "images").mkdir(parents=True, exist_ok=True)
        (args.output / split / "labels").mkdir(parents=True, exist_ok=True)

    manifest_path = args.output / "roi_manifest.jsonl"
    output_lists = {"train": [], "val": []}
    counters = Counter()
    with manifest_path.open("w", encoding="utf-8") as manifest:
        for split in ("train", "val"):
            for source_index, image_value in enumerate(split_unique[split]):
                image_path = Path(image_value)
                image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
                if image is None:
                    raise ValueError(f"unreadable image: {image_path}")
                h, w = image.shape[:2]
                labels = load_labels(label_path(image_path, root))
                cube_boxes = [
                    absolute_xyxy(item, w, h) for item in labels if item[0] == 0
                ]
                fallback = False
                if not cube_boxes:
                    fallback = True
                    if labels:
                        all_boxes = np.asarray([absolute_xyxy(item, w, h) for item in labels])
                        union = np.r_[all_boxes[:, :2].min(axis=0), all_boxes[:, 2:].max(axis=0)]
                    else:
                        union = np.asarray([0, 0, w, h], dtype=np.float64)
                    cube_boxes = [union]
                for cube_index, cube_box in enumerate(cube_boxes):
                    low, high = square_bounds(cube_box, args.scale)
                    transformed, intersect_outside = transform_labels(
                        labels, w, h, low, high
                    )
                    output_id = f"{split}_{source_index:06d}_{cube_index:02d}"
                    image_out = args.output / split / "images" / f"{output_id}.jpg"
                    label_out = args.output / split / "labels" / f"{output_id}.txt"
                    crop = crop_resize(image, low, high, args.size)
                    if not cv2.imwrite(
                        str(image_out),
                        crop,
                        [cv2.IMWRITE_JPEG_QUALITY, args.jpeg_quality],
                    ):
                        raise OSError(f"failed to write {image_out}")
                    label_out.write_text(
                        "".join(
                            f"{int(item[0])} {item[1]:.9f} {item[2]:.9f} "
                            f"{item[3]:.9f} {item[4]:.9f}\n"
                            for item in transformed
                        ),
                        encoding="utf-8",
                    )
                    repetitions = split_occurrences[split][image_value]
                    output_lists[split].extend([str(image_out.resolve())] * repetitions)
                    transformed_counts = Counter(int(item[0]) for item in transformed)
                    record = {
                        "split": split,
                        "source_image": image_value,
                        "source_occurrences": repetitions,
                        "source_cube_index": None if fallback else cube_index,
                        "fallback_no_cube": fallback,
                        "source_cube_count": 0 if fallback else len(cube_boxes),
                        "crop_xyxy_unclipped": [*low.tolist(), *high.tolist()],
                        "crop_size_before_resize": int(high[0] - low[0]),
                        "output_size": args.size,
                        "output_image": str(image_out.resolve()),
                        "output_label": str(label_out.resolve()),
                        "transformed_class_counts": {
                            str(key): value for key, value in sorted(transformed_counts.items())
                        },
                        "intersecting_box_center_outside_count": intersect_outside,
                    }
                    manifest.write(json.dumps(record, ensure_ascii=False) + "\n")
                    counters["roi_unique"] += 1
                    counters["roi_weighted"] += repetitions
                    counters["fallback_no_cube"] += int(fallback)
                    counters["intersecting_box_center_outside"] += intersect_outside
                    for key, value in transformed_counts.items():
                        counters[f"class_{key}_unique"] += value
                        counters[f"class_{key}_weighted"] += value * repetitions

    for split, paths in output_lists.items():
        (args.output / f"{split}.txt").write_text(
            "".join(path + "\n" for path in paths), encoding="utf-8"
        )
    (args.output / "data.yaml").write_text(
        f"path: {args.output.resolve()}\n"
        "train: train.txt\n"
        "val: val.txt\n"
        "nc: 3\n"
        "names:\n  0: cube\n  1: center\n  2: vertex\n"
        "flip_idx: []\n",
        encoding="utf-8",
    )
    result = {
        "schema": "aligned-roi-dataset-v1",
        "source_data_yaml": str(args.data_yaml),
        "crop_scale": args.scale,
        "output_size": args.size,
        "source_unique_counts": {key: len(value) for key, value in split_unique.items()},
        "source_record_counts": {
            key: sum(split_occurrences[key][value] for value in split_unique[key])
            for key in ("train", "val")
        },
        "output_list_counts": {key: len(value) for key, value in output_lists.items()},
        "counters": dict(counters),
        "instance_semantics": (
            "Each cube defines a crop; every original target whose center is in the crop "
            "is retained. No point-to-cube identity is fabricated."
        ),
        "hash_policy": "No content hashes required by this execution plan.",
    }
    (args.output / "dataset_manifest.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
