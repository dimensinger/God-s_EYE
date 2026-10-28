"""Extract complete GT cube boxes and points for the frozen 3059-frame list.

Run this on workstation_2. It reads labels only; predictions are treated as an
immutable frame/image-size inventory.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def label_path(image_path: Path) -> Path:
    return Path(str(image_path).replace("/images/", "/labels/")).with_suffix(".txt")


def parse_label(path: Path, width: int, height: int) -> tuple[list[dict], list[dict]]:
    boxes: list[dict] = []
    points: list[dict] = []
    if not path.is_file():
        return boxes, points
    for line_index, line in enumerate(path.read_text(encoding="utf-8").splitlines()):
        if not line.strip():
            continue
        values = line.split()
        cls = int(float(values[0]))
        x, y, w, h = map(float, values[1:5])
        x, y, w, h = x * width, y * height, w * width, h * height
        if cls == 0:
            boxes.append({
                "gt_box_id": len(boxes),
                "xyxy": [x - w / 2, y - h / 2, x + w / 2, y + h / 2],
                "label_line": line_index,
            })
        elif cls in (1, 2):
            points.append({
                "gt_point_id": len(points),
                "kind": "center" if cls == 1 else "vertex",
                "xy_full": [x, y],
                "label_line": line_index,
            })
    return boxes, points


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    rows = []
    missing_labels = []
    totals = {"frames": 0, "gt_boxes": 0, "gt_points": 0, "center": 0, "vertex": 0}
    with args.raw.open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            raw = json.loads(line)
            h, w = raw["image_hw"]
            source = Path(raw["source"])
            label = label_path(source)
            boxes, points = parse_label(label, w, h)
            if not label.is_file():
                missing_labels.append(str(label))
            row = {
                "frame_id": raw["frame_id"],
                "source": raw["source"],
                "image_hw": raw["image_hw"],
                "label_path": str(label),
                "label_exists": label.is_file(),
                "gt_boxes": boxes,
                "gt_points": points,
            }
            rows.append(row)
            totals["frames"] += 1
            totals["gt_boxes"] += len(boxes)
            totals["gt_points"] += len(points)
            for point in points:
                totals[point["kind"]] += 1
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
        encoding="utf-8",
    )
    print(json.dumps({**totals, "missing_labels": missing_labels}, ensure_ascii=False))
    return 0 if totals["frames"] == 3059 and not missing_labels else 2


if __name__ == "__main__":
    raise SystemExit(main())
