#!/usr/bin/env python3
"""Run Ultralytics' real label verifier on fixed materialized mask probes."""

from __future__ import annotations

import argparse
import hashlib
import inspect
import json
from pathlib import Path
import shutil
import tempfile


DEFAULT_PROBES = ("000002", "000066", "000573", "001372", "001889", "003390")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def label_for_image(dataset_root: Path, image: Path) -> Path:
    relative = image.relative_to(dataset_root)
    if relative.parts[0] != "images":
        raise ValueError(f"not a dataset image: {image}")
    return dataset_root / Path("labels", *relative.parts[1:]).with_suffix(".txt")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--sample-id", action="append")
    parser.add_argument("--expected-ultralytics", default="8.4.37")
    args = parser.parse_args()

    import ultralytics
    from ultralytics.data.utils import verify_image_label

    if ultralytics.__version__ != args.expected_ultralytics:
        parser.error(
            f"expected existing Ultralytics {args.expected_ultralytics}, found {ultralytics.__version__}"
        )
    dataset_root = args.dataset.resolve()
    records = {
        record["sample_id"]: record
        for record in (
            json.loads(line)
            for line in (dataset_root / "source_inventory.jsonl").read_text(encoding="utf-8").splitlines()
            if line.strip()
        )
    }
    probes = tuple(args.sample_id or DEFAULT_PROBES)
    missing_probes = sorted(set(probes) - set(records))
    if missing_probes:
        parser.error(f"probe sample IDs are missing: {missing_probes}")
    results = []
    failures = []
    with tempfile.TemporaryDirectory(prefix="yolo11n-seg-materialization-") as directory:
        temporary = Path(directory)
        for sample_id in probes:
            record = records[sample_id]
            views = [record["views"]["roi"][0], record["views"]["full"]]
            for view_index, relative in enumerate(views):
                source_image = dataset_root / relative
                source_label = label_for_image(dataset_root, source_image)
                copied_image = temporary / f"{sample_id}_{view_index}{source_image.suffix}"
                copied_label = copied_image.with_suffix(".txt")
                shutil.copyfile(source_image, copied_image)
                shutil.copyfile(source_label, copied_label)
                label_rows = [line.split() for line in source_label.read_text(encoding="utf-8").splitlines() if line]
                token_counts = [len(row) for row in label_rows]
                checked = verify_image_label(
                    (str(copied_image), str(copied_label), "", False, 1, 0, 0, True)
                )
                (
                    _, verified_labels, shape, segments, _, missing, found, empty, corrupt, message
                ) = checked
                returned_labels = 0 if verified_labels is None else int(len(verified_labels))
                returned_segments = 0 if segments is None else int(len(segments))
                returned_vertex_counts = [] if segments is None else [int(len(segment)) for segment in segments]
                passed = (
                    int(missing) == 0
                    and int(found) == 1
                    and int(empty) == 0
                    and int(corrupt) == 0
                    and returned_labels == len(label_rows)
                    and returned_segments == len(label_rows)
                    and all(count == 2001 for count in token_counts)
                    and all(count == 1000 for count in returned_vertex_counts)
                )
                item = {
                    "sample_id": sample_id,
                    "split": record["split"],
                    "view": "roi" if view_index == 0 else "full",
                    "image": relative,
                    "image_sha256": sha256_file(source_image),
                    "label": source_label.relative_to(dataset_root).as_posix(),
                    "label_sha256": sha256_file(source_label),
                    "source_label_rows": len(label_rows),
                    "source_row_token_counts": token_counts,
                    "returned_labels": returned_labels,
                    "returned_segments": returned_segments,
                    "returned_vertex_counts": returned_vertex_counts,
                    "image_shape": None if shape is None else list(shape),
                    "missing": int(missing),
                    "found": int(found),
                    "empty": int(empty),
                    "corrupt": int(corrupt),
                    "message": str(message),
                    "passed": passed,
                }
                results.append(item)
                if not passed:
                    failures.append({"sample_id": sample_id, "view": item["view"]})
    source_path = Path(inspect.getsourcefile(verify_image_label) or "")
    report = {
        "schema": "yolo11n-seg-materialization-audit-v1",
        "status": "PASS" if not failures else "FAIL",
        "dataset": str(dataset_root),
        "dataset_manifest_sha256": sha256_file(dataset_root / "dataset_manifest.json"),
        "ultralytics": ultralytics.__version__,
        "verify_image_label_source": str(source_path),
        "verify_image_label_source_sha256": sha256_file(source_path),
        "probe_contract": {
            "sample_ids": list(probes),
            "views_per_sample": ["roi", "full"],
            "expected_points_per_polygon": 1000,
            "source_files_were_copied_before_verification": True,
        },
        "results": results,
        "failures": failures,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2, allow_nan=False))
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
