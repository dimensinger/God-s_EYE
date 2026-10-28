#!/usr/bin/env python3
"""Convert one original YOLO split to the common point evaluation manifest."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2

try:
    from tools.audit_aligned_point_dataset import iter_records, label_path, parse_simple_yaml
    from tools.prepare_aligned_roi_dataset import load_labels
except ModuleNotFoundError:
    from audit_aligned_point_dataset import iter_records, label_path, parse_simple_yaml
    from prepare_aligned_roi_dataset import load_labels


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-yaml", type=Path, required=True)
    parser.add_argument("--split", choices=("train", "val"), default="val")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("output must not exist")
    config = parse_simple_yaml(args.data_yaml)
    root = Path(str(config["path"]))
    list_path = root / str(config[args.split])
    unique = {}
    for row in iter_records(list_path, root, args.split):
        unique.setdefault(row["image"], row)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as handle:
        for index, image_value in enumerate(sorted(unique)):
            image_path = Path(image_value)
            image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
            if image is None:
                raise ValueError(f"unreadable image: {image_path}")
            h, w = image.shape[:2]
            labels = load_labels(label_path(image_path, root))
            cubes, points = [], []
            for item in labels:
                class_id, x, y, width, height = item
                if class_id == 0:
                    cubes.append(
                        {
                            "instance_id": len(cubes),
                            "bbox_xyxy": [
                                (x - width / 2) * w,
                                (y - height / 2) * h,
                                (x + width / 2) * w,
                                (y + height / 2) * h,
                            ],
                        }
                    )
                elif class_id in (1, 2):
                    points.append(
                        {
                            "kind": "center" if class_id == 1 else "vertex",
                            "xy_original_px": [x * w, y * h],
                            "instance_id": None,
                            "instance_assignment": "not_available_in_yolo_labels",
                        }
                    )
            row = {
                "sample_id": f"{args.split}_{index:06d}",
                "split": "development",
                "source_split": args.split,
                "image_width": w,
                "image_height": h,
                "image": {"local_path": str(image_path)},
                "cube_instances": cubes,
                "points": points,
                "video_id": f"original_{args.split}_unknown_source",
                "teacher_exposure": "legacy_validation_selection"
                if args.split == "val"
                else "legacy_train",
                "blind_eligible": False,
            }
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(json.dumps({"split": args.split, "records": len(unique), "output": str(args.output)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
