#!/usr/bin/env python3
"""Audit whether YOLO point labels can be assigned to cube instances."""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path

from audit_aligned_point_dataset import iter_records, label_path, parse_simple_yaml


def contains(box, point, padding_ratio=0.0):
    _, x, y, w, h = box
    margin_x, margin_y = w * padding_ratio, h * padding_ratio
    return (
        x - w / 2 - margin_x <= point[1] <= x + w / 2 + margin_x
        and y - h / 2 - margin_y <= point[2] <= y + h / 2 + margin_y
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-yaml", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("output must not exist")
    config = parse_simple_yaml(args.data_yaml)
    root = Path(str(config["path"]))
    rows = []
    for split in ("train", "val"):
        list_path = root / str(config[split])
        rows.extend(iter_records(list_path, root, split))
    unique = {}
    for row in rows:
        unique.setdefault(row["image"], row)

    totals = Counter()
    examples = {"no_cube": [], "multi_cube": [], "outside": [], "ambiguous": []}
    per_source = {}
    for image_value, row in sorted(unique.items()):
        image = Path(image_value)
        labels = []
        for raw in label_path(image, root).read_text(encoding="utf-8").splitlines():
            fields = raw.split()
            if not fields:
                continue
            labels.append((int(float(fields[0])), *map(float, fields[1:])))
        cubes = [item for item in labels if item[0] == 0]
        points = [item for item in labels if item[0] in (1, 2)]
        source = (row["split"], row["source_group"])
        stats = per_source.setdefault(
            "|".join(source),
            Counter(images=0, cubes=0, points=0, unique=0, outside=0, ambiguous=0),
        )
        stats["images"] += 1
        stats["cubes"] += len(cubes)
        stats["points"] += len(points)
        totals["images"] += 1
        totals["cubes"] += len(cubes)
        totals["points"] += len(points)
        if not cubes:
            totals["images_no_cube"] += 1
            if len(examples["no_cube"]) < 30:
                examples["no_cube"].append(image_value)
        if len(cubes) > 1:
            totals["images_multi_cube"] += 1
            if len(examples["multi_cube"]) < 30:
                examples["multi_cube"].append({"image": image_value, "cubes": len(cubes)})
        for point_index, point in enumerate(points):
            candidates = [index for index, cube in enumerate(cubes) if contains(cube, point)]
            if len(candidates) == 1:
                outcome = "unique"
            elif not candidates:
                outcome = "outside"
            else:
                outcome = "ambiguous"
            totals[outcome] += 1
            stats[outcome] += 1
            if outcome != "unique" and len(examples[outcome]) < 100:
                examples[outcome].append(
                    {
                        "image": image_value,
                        "point_index": point_index,
                        "point_class": point[0],
                        "candidate_cube_indices": candidates,
                        "cube_count": len(cubes),
                    }
                )

    result = {
        "schema": "cube-point-association-audit-v1",
        "rule": "point center inside unpadded YOLO cube box",
        "totals": dict(totals),
        "per_split_source": {key: dict(value) for key, value in sorted(per_source.items())},
        "examples": examples,
        "decision": (
            "DIRECT_GENERATION_ALLOWED"
            if not totals["outside"] and not totals["ambiguous"] and not totals["images_no_cube"]
            else "REQUIRES_EXPLICIT_EXCEPTION_POLICY_BEFORE_ROI_GENERATION"
        ),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
