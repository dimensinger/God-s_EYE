#!/usr/bin/env python3
"""Audit the original YOLO point dataset without hashing image contents.

The train list is intentionally read as a list, not a set: repeated entries
carry the historical sampling weight and are part of the training recipe.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
from typing import Iterable


IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def parse_simple_yaml(path: Path) -> dict:
    """Read only the scalar keys used by the frozen YOLO dataset YAML."""
    result: dict[str, object] = {}
    names: dict[int, str] = {}
    in_names = False
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.split("#", 1)[0].rstrip()
        if not line.strip():
            continue
        stripped = line.strip()
        if stripped == "names:":
            in_names = True
            continue
        if in_names and line[:1].isspace() and ":" in stripped:
            key, value = stripped.split(":", 1)
            names[int(key)] = value.strip().strip("'\"")
            continue
        in_names = False
        if ":" in stripped:
            key, value = stripped.split(":", 1)
            result[key] = value.strip().strip("'\"")
    result["names"] = names
    return result


def image_size(path: Path) -> tuple[int, int]:
    try:
        from PIL import Image
        with Image.open(path) as image:
            image.verify()
        with Image.open(path) as image:
            return image.size
    except ImportError:
        import cv2
        image = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError("decoder returned no image")
        return int(image.shape[1]), int(image.shape[0])


def label_path(image: Path, root: Path) -> Path:
    try:
        relative = image.relative_to(root / "images")
    except ValueError as exc:
        raise ValueError("image is outside dataset images directory") from exc
    return (root / "labels" / relative).with_suffix(".txt")


def iter_records(list_path: Path, root: Path, split: str) -> Iterable[dict]:
    for list_index, raw in enumerate(
        list_path.read_text(encoding="utf-8").splitlines(), start=1
    ):
        value = raw.strip()
        if not value:
            continue
        image = Path(value)
        if not image.is_absolute():
            image = (root / image).resolve()
        yield {
            "split": split,
            "list_index": list_index,
            "image": str(image),
            "source_group": image.parent.name,
        }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-yaml", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    config = parse_simple_yaml(args.data_yaml)
    root = Path(str(config["path"]))
    names = {int(k): str(v) for k, v in dict(config["names"]).items()}
    args.output.mkdir(parents=True, exist_ok=False)

    records: list[dict] = []
    for split in ("train", "val"):
        list_path = Path(str(config[split]))
        if not list_path.is_absolute():
            list_path = root / list_path
        records.extend(iter_records(list_path, root, split))

    multiplicity = Counter(row["image"] for row in records)
    unique_details: dict[str, dict] = {}
    issue_counts = Counter()
    class_counts = Counter()
    issues: list[dict] = []
    for image_value in sorted(multiplicity):
        image = Path(image_value)
        detail = {
            "image": image_value,
            "occurrences": multiplicity[image_value],
            "image_exists": image.is_file(),
            "label": None,
            "label_exists": False,
            "width": None,
            "height": None,
            "objects": 0,
            "class_counts": {},
            "issues": [],
        }
        if image.suffix.lower() not in IMAGE_SUFFIXES:
            detail["issues"].append("unexpected_image_suffix")
        if image.is_file():
            try:
                detail["width"], detail["height"] = image_size(image)
            except Exception as exc:
                detail["issues"].append(f"bad_image:{type(exc).__name__}:{exc}")
        else:
            detail["issues"].append("missing_image")
        try:
            label = label_path(image, root)
            detail["label"] = str(label)
            detail["label_exists"] = label.is_file()
        except ValueError as exc:
            label = None
            detail["issues"].append(str(exc))
        local_classes = Counter()
        if label is None or not label.is_file():
            detail["issues"].append("missing_label")
        else:
            for line_number, raw in enumerate(
                label.read_text(encoding="utf-8").splitlines(), start=1
            ):
                fields = raw.split()
                if not fields:
                    continue
                if len(fields) != 5:
                    detail["issues"].append(f"label_fields:{line_number}")
                    continue
                try:
                    class_value = float(fields[0])
                    if not class_value.is_integer():
                        raise ValueError("non-integral class id")
                    class_id = int(class_value)
                    values = [float(value) for value in fields[1:]]
                except ValueError:
                    detail["issues"].append(f"label_parse:{line_number}")
                    continue
                if class_id not in names:
                    detail["issues"].append(f"unknown_class:{line_number}:{class_id}")
                if not all(value == value and abs(value) != float("inf") for value in values):
                    detail["issues"].append(f"nonfinite_label:{line_number}")
                elif not (
                    0 <= values[0] <= 1
                    and 0 <= values[1] <= 1
                    and 0 < values[2] <= 1
                    and 0 < values[3] <= 1
                ):
                    detail["issues"].append(f"label_range:{line_number}")
                local_classes[class_id] += 1
        detail["objects"] = sum(local_classes.values())
        detail["class_counts"] = {
            str(class_id): local_classes[class_id] for class_id in sorted(local_classes)
        }
        for class_id, count in local_classes.items():
            class_counts[class_id] += count * multiplicity[image_value]
        for issue in detail["issues"]:
            issue_counts[issue.split(":", 1)[0]] += 1
        if detail["issues"]:
            issues.append({"image": image_value, "issues": detail["issues"]})
        unique_details[image_value] = detail

    split_rows: dict[str, list[dict]] = defaultdict(list)
    for row in records:
        split_rows[row["split"]].append(row)
    summary_splits = {}
    for split, rows in split_rows.items():
        unique = sorted({row["image"] for row in rows})
        groups = Counter(row["source_group"] for row in rows)
        unique_groups = Counter(Path(value).parent.name for value in unique)
        histogram = Counter(multiplicity[value] for value in unique)
        summary_splits[split] = {
            "records": len(rows),
            "unique_paths": len(unique),
            "source_record_counts": dict(sorted(groups.items())),
            "source_unique_path_counts": dict(sorted(unique_groups.items())),
            "multiplicity_histogram": {
                str(key): value for key, value in sorted(histogram.items())
            },
        }

    with (args.output / "source_records.jsonl").open("w", encoding="utf-8") as handle:
        for row in records:
            detail = unique_details[row["image"]]
            output = {
                **row,
                "occurrences": detail["occurrences"],
                "label": detail["label"],
                "width": detail["width"],
                "height": detail["height"],
                "objects": detail["objects"],
                "class_counts": detail["class_counts"],
                "issues": detail["issues"],
            }
            handle.write(json.dumps(output, ensure_ascii=False) + "\n")
    (args.output / "issues.json").write_text(
        json.dumps(issues, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    summary = {
        "schema": "aligned-point-dataset-inventory-v1",
        "data_yaml": str(args.data_yaml),
        "dataset_root": str(root),
        "names": {str(key): value for key, value in names.items()},
        "splits": summary_splits,
        "unique_images_total": len(unique_details),
        "weighted_class_counts": {
            str(key): value for key, value in sorted(class_counts.items())
        },
        "unique_images_with_issues": len(issues),
        "issue_counts": dict(sorted(issue_counts.items())),
        "hash_policy": "No content hashes; counts, source lists, sampling multiplicity and labels audited.",
    }
    (args.output / "source_inventory.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 1 if issues else 0


if __name__ == "__main__":
    raise SystemExit(main())
