#!/usr/bin/env python3
"""Prepare exact-list locator and A192 datasets from frozen source records."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import random
import shutil

import cv2
import numpy as np


def lines(path: Path) -> list[str]:
    return [x.strip() for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]


def label_path(image: str | Path) -> Path:
    text = str(image).replace("/images/", "/labels/").replace("\\images\\", "\\labels\\")
    return Path(text).with_suffix(".txt")


def safe_crop(image: np.ndarray, xyxy: list[int], value: int = 114) -> np.ndarray:
    x0, y0, x1, y1 = map(int, xyxy)
    if x1 <= x0 or y1 <= y0:
        raise ValueError(f"invalid crop: {xyxy}")
    out = np.full((y1 - y0, x1 - x0, 3), value, np.uint8)
    h, w = image.shape[:2]
    sx0, sy0, sx1, sy1 = max(0, x0), max(0, y0), min(w, x1), min(h, y1)
    if sx1 > sx0 and sy1 > sy0:
        out[sy0 - y0:sy1 - y0, sx0 - x0:sx1 - x0] = image[sy0:sy1, sx0:sx1]
    return out


def filter_labels(source: Path, keep: dict[int, int]) -> tuple[list[str], dict[int, int]]:
    output, counts = [], {new: 0 for new in keep.values()}
    if not source.is_file():
        return output, counts
    for raw in source.read_text(encoding="utf-8").splitlines():
        fields = raw.split()
        if not fields:
            continue
        old = int(float(fields[0]))
        if old in keep:
            new = keep[old]
            output.append(" ".join([str(new), *fields[1:]]))
            counts[new] += 1
    return output, counts


def unique_order(items: list[str]) -> list[str]:
    return list(dict.fromkeys(items))


def inspect(args) -> dict:
    source_train, source_val = lines(args.source_train), lines(args.source_val)
    roi_train, roi_val = lines(args.roi_train), lines(args.roi_val)
    rows = [json.loads(x) for x in args.roi_manifest.read_text(encoding="utf-8").splitlines() if x.strip()]
    by_output = {str(Path(r["output_image"])): r for r in rows}
    missing_roi = [x for x in unique_order(roi_train + roi_val) if x not in by_output]
    result = {
        "schema": "locator-a192-data-preflight-v1",
        "source": {
            "train_records": len(source_train), "train_unique": len(set(source_train)),
            "val_records": len(source_val), "val_unique": len(set(source_val)),
        },
        "roi": {
            "train_records": len(roi_train), "train_unique": len(set(roi_train)),
            "val_records": len(roi_val), "val_unique": len(set(roi_val)),
            "manifest_rows": len(rows), "missing_manifest_mappings": len(missing_roi),
        },
    }
    expected = (21036, 12759, 300, 300, 21528, 313)
    actual = (len(source_train), len(set(source_train)), len(source_val), len(set(source_val)),
              len(roi_train), len(roi_val))
    if actual != expected or missing_roi:
        raise RuntimeError(f"frozen data counts/mappings differ: {actual}, missing={len(missing_roi)}")
    return result


def prepare_locator(records: list[str], split: str, root: Path) -> dict:
    unique = unique_order(records)
    mapping, missing, boxes = {}, 0, 0
    image_dir, label_dir = root / "images" / split, root / "labels" / split
    image_dir.mkdir(parents=True, exist_ok=True)
    label_dir.mkdir(parents=True, exist_ok=True)
    for index, source in enumerate(unique):
        src = Path(source)
        suffix = src.suffix.lower() or ".jpg"
        destination = image_dir / f"{split}_{index:06d}{suffix}"
        os.symlink(src, destination)
        kept, counts = filter_labels(label_path(src), {0: 0})
        (label_dir / f"{split}_{index:06d}.txt").write_text("\n".join(kept) + ("\n" if kept else ""), encoding="utf-8")
        # Keep the link path. Resolving it would make Ultralytics discover the
        # original three-class labels beside the source image instead of this
        # isolated one-class label directory.
        mapping[source] = str(destination.absolute())
        boxes += counts[0]
        missing += int(not kept)
    output_list = root / f"{split}.txt"
    output_list.write_text("\n".join(mapping[x] for x in records) + "\n", encoding="utf-8")
    return {"records": len(records), "unique": len(unique), "boxes": boxes,
            "images_without_cube": missing, "list": str(output_list)}


def prepare_points(records: list[str], split: str, root: Path, rows: dict[str, dict]) -> dict:
    unique = unique_order(records)
    image_dir, label_dir = root / "images" / split, root / "labels" / split
    image_dir.mkdir(parents=True, exist_ok=True)
    label_dir.mkdir(parents=True, exist_ok=True)
    mapping, class_counts, empty, collisions = {}, {0: 0, 1: 0}, 0, 0
    metadata = []
    for index, old_output in enumerate(unique):
        row = rows[old_output]
        image = cv2.imread(row["source_image"], cv2.IMREAD_COLOR)
        if image is None:
            raise FileNotFoundError(row["source_image"])
        crop = safe_crop(image, row["crop_xyxy_unclipped"])
        resized = cv2.resize(crop, (192, 192), interpolation=cv2.INTER_AREA)
        image_path = image_dir / f"{split}_{index:06d}.jpg"
        if not cv2.imwrite(str(image_path), resized, [cv2.IMWRITE_JPEG_QUALITY, 95]):
            raise OSError(f"failed to write {image_path}")
        kept, counts = filter_labels(Path(row["output_label"]), {1: 0, 2: 1})
        (label_dir / f"{split}_{index:06d}.txt").write_text("\n".join(kept) + ("\n" if kept else ""), encoding="utf-8")
        for key in class_counts:
            class_counts[key] += counts[key]
        empty += int(not kept)
        occupied = set()
        for item in kept:
            fields = item.split()
            key = (int(fields[0]), min(95, int(float(fields[1]) * 96)), min(95, int(float(fields[2]) * 96)))
            collisions += int(key in occupied)
            occupied.add(key)
        mapping[old_output] = str(image_path.resolve())
        metadata.append({
            "split": split, "image": str(image_path.resolve()), "label": str((label_dir / f"{split}_{index:06d}.txt").resolve()),
            "source_image": row["source_image"], "source_roi_image": old_output,
            "crop_xyxy_unclipped": row["crop_xyxy_unclipped"],
            "crop_side_original_px": row["crop_xyxy_unclipped"][2] - row["crop_xyxy_unclipped"][0],
        })
    output_list = root / f"{split}.txt"
    output_list.write_text("\n".join(mapping[x] for x in records) + "\n", encoding="utf-8")
    with (root / f"{split}_metadata.jsonl").open("w", encoding="utf-8") as handle:
        for row in metadata:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    return {"records": len(records), "unique": len(unique), "class_counts": class_counts,
            "empty_images": empty, "same_class_same_stride2_cell_collisions": collisions,
            "list": str(output_list), "metadata": str(root / f"{split}_metadata.jsonl")}


def prepare_calibration(source_train: list[str], root: Path, count: int, seed: int) -> dict:
    unique = unique_order(source_train)
    synth = [x for x in unique if "/synth_train/" in x.replace("\\", "/")]
    real = [x for x in unique if "/real_train/" in x.replace("\\", "/")]
    rng = random.Random(seed)
    rng.shuffle(synth); rng.shuffle(real)
    real_count = round(count * len(real) / len(unique))
    selected = synth[:count - real_count] + real[:real_count]
    rng.shuffle(selected)
    image_dir = root / "images"
    image_dir.mkdir(parents=True, exist_ok=True)
    copied = []
    for index, source in enumerate(selected):
        destination = image_dir / f"calibration_{index:04d}{Path(source).suffix.lower()}"
        shutil.copy2(source, destination)
        copied.append({"source": source, "image": str(destination.resolve()),
                       "kind": "real" if "/real_train/" in source.replace("\\", "/") else "synthetic"})
    (root / "manifest.json").write_text(json.dumps({"seed": seed, "count": len(copied), "records": copied}, indent=2) + "\n", encoding="utf-8")
    return {"count": len(copied), "real": real_count, "synthetic": count - real_count,
            "manifest": str(root / "manifest.json")}


def repair_locator_list(records: list[str], split: str, root: Path) -> dict:
    mapping = {}
    for index, source in enumerate(unique_order(records)):
        candidate = root / "images" / split / f"{split}_{index:06d}{Path(source).suffix.lower()}"
        label = root / "labels" / split / f"{split}_{index:06d}.txt"
        if not candidate.is_symlink() or not label.is_file():
            raise FileNotFoundError(f"missing isolated locator pair: {candidate}, {label}")
        if any(int(float(x.split()[0])) != 0 for x in label.read_text().splitlines() if x.strip()):
            raise RuntimeError(f"non-cube class in {label}")
        mapping[source] = str(candidate.absolute())
    target = root / f"{split}.txt"
    target.write_text("\n".join(mapping[x] for x in records) + "\n", encoding="utf-8")
    return {"split": split, "records": len(records), "unique": len(mapping), "list": str(target)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-train", type=Path, required=True)
    parser.add_argument("--source-val", type=Path, required=True)
    parser.add_argument("--roi-train", type=Path, required=True)
    parser.add_argument("--roi-val", type=Path, required=True)
    parser.add_argument("--roi-manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--calibration-count", type=int, default=256)
    parser.add_argument("--seed", type=int, default=20260913)
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--repair-locator-lists", action="store_true")
    args = parser.parse_args()
    audit = inspect(args)
    if args.repair_locator_lists:
        result = {"status": "REPAIRED", "train": repair_locator_list(lines(args.source_train), "train", args.output / "locator"),
                  "val": repair_locator_list(lines(args.source_val), "val", args.output / "locator")}
        print(json.dumps(result, indent=2))
        return
    if not args.execute:
        print(json.dumps({**audit, "status": "READY_NOT_EXECUTED"}, indent=2))
        return
    if args.output.exists():
        parser.error("output must not exist")
    args.output.mkdir(parents=True)
    source_train, source_val = lines(args.source_train), lines(args.source_val)
    roi_train, roi_val = lines(args.roi_train), lines(args.roi_val)
    manifest_rows = [json.loads(x) for x in args.roi_manifest.read_text(encoding="utf-8").splitlines() if x.strip()]
    by_output = {str(Path(r["output_image"])): r for r in manifest_rows}
    result = {**audit, "status": "COMPLETED", "output": str(args.output.resolve())}
    result["locator"] = {
        "train": prepare_locator(source_train, "train", args.output / "locator"),
        "val": prepare_locator(source_val, "val", args.output / "locator"),
    }
    (args.output / "locator" / "data.yaml").write_text(
        f"path: {str((args.output / 'locator').resolve())}\ntrain: train.txt\nval: val.txt\nnames:\n  0: cube\n", encoding="utf-8")
    result["points192"] = {
        "train": prepare_points(roi_train, "train", args.output / "points192", by_output),
        "val": prepare_points(roi_val, "val", args.output / "points192", by_output),
    }
    result["calibration"] = prepare_calibration(source_train, args.output / "calibration256", args.calibration_count, args.seed)
    (args.output / "dataset_audit.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
