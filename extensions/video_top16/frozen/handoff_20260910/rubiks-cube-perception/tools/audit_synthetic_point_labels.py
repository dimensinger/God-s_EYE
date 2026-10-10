#!/usr/bin/env python3
"""Summarize a flat directory of three-class YOLO cube/center/vertex labels."""

from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("label_directory", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    files = sorted(args.label_directory.glob("*.txt"))
    class_lines: Counter[int] = Counter()
    size_by_class: dict[int, Counter[tuple[float, float]]] = {0: Counter(), 1: Counter(), 2: Counter()}
    files_with_class: Counter[int] = Counter()
    files_with_both_point_classes = 0
    malformed = 0
    nonfinite_or_outside = 0
    for path in files:
        present: set[int] = set()
        for line in path.read_text(encoding="utf-8-sig").splitlines():
            fields = line.split()
            try:
                values = [float(value) for value in fields]
            except ValueError:
                malformed += 1
                continue
            if len(values) != 5 or int(values[0]) not in (0, 1, 2):
                malformed += 1
                continue
            label = int(values[0])
            xywh = values[1:]
            if not all(0 <= value <= 1 for value in xywh):
                nonfinite_or_outside += 1
            class_lines[label] += 1
            present.add(label)
            size_by_class[label][(xywh[2], xywh[3])] += 1
        for label in present:
            files_with_class[label] += 1
        files_with_both_point_classes += int(1 in present and 2 in present)
    result = {
        "schema": "synthetic-yolo-point-label-audit-v1",
        "label_directory": str(args.label_directory.resolve()),
        "file_count": len(files),
        "class_order": {"0": "cube", "1": "center", "2": "vertex"},
        "class_line_counts": {str(key): class_lines[key] for key in range(3)},
        "files_with_class": {str(key): files_with_class[key] for key in range(3)},
        "files_with_both_point_classes": files_with_both_point_classes,
        "malformed_line_count": malformed,
        "coordinate_outside_unit_interval_count": nonfinite_or_outside,
        "most_common_box_sizes": {
            str(label): [
                {"wh_normalized": list(size), "count": count}
                for size, count in size_by_class[label].most_common(10)
            ]
            for label in range(3)
        },
        "point_coordinate_contract": "YOLO box center; box width/height are encoding, not uncertainty",
    }
    text = json.dumps(result, indent=2, allow_nan=False)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
