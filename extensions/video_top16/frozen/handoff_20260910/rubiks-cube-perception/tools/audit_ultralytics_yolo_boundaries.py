#!/usr/bin/env python3
"""Exercise Ultralytics' label verifier on a copied boundary-crossing sample."""

from __future__ import annotations

import argparse
import hashlib
import inspect
import json
from pathlib import Path
import shutil
import tempfile


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--label", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    import numpy as np
    import ultralytics
    from ultralytics.data.utils import verify_image_label

    rows = np.loadtxt(args.label, dtype=np.float64, ndmin=2)
    if rows.shape[1] != 5:
        raise ValueError("expected detection labels with five columns")
    numeric_outside = int(np.count_nonzero((rows[:, 1:] < 0) | (rows[:, 1:] > 1)))
    edges = np.column_stack((
        rows[:, 1] - rows[:, 3] / 2,
        rows[:, 2] - rows[:, 4] / 2,
        rows[:, 1] + rows[:, 3] / 2,
        rows[:, 2] + rows[:, 4] / 2,
    ))
    edge_crossing_rows = np.flatnonzero(np.any((edges < 0) | (edges > 1), axis=1)).tolist()
    with tempfile.TemporaryDirectory(prefix="yolo-boundary-audit-") as directory:
        copied_image = Path(directory) / args.image.name
        copied_label = Path(directory) / args.label.name
        shutil.copyfile(args.image, copied_image)
        shutil.copyfile(args.label, copied_label)
        checked = verify_image_label((str(copied_image), str(copied_label), "", False, 3, 0, 0, False))
        _, verified_labels, shape, _, _, missing, found, empty, corrupt, message = checked
    source_path = Path(inspect.getsourcefile(verify_image_label) or "")
    source = inspect.getsource(verify_image_label)
    result = {
        "schema": "ultralytics-boundary-label-audit-v1",
        "ultralytics_version": ultralytics.__version__,
        "image": str(args.image.resolve()),
        "image_sha256": sha256_file(args.image),
        "label": str(args.label.resolve()),
        "label_sha256": sha256_file(args.label),
        "label_row_count": len(rows),
        "numeric_xywh_values_outside_unit_interval": numeric_outside,
        "rows_whose_derived_xyxy_crosses_image_boundary": edge_crossing_rows,
        "verifier": {
            "source_file": str(source_path.resolve()) if source_path else None,
            "source_sha256": sha256_file(source_path) if source_path.is_file() else None,
            "checks_raw_xywh_max_with_tolerance_1_01": "points.max() <= 1.01" in source,
            "checks_raw_xywh_min_with_tolerance_minus_0_01": "lb.min() >= -0.01" in source,
            "derives_xyxy_for_detection_boundary_rejection": False,
            "missing": int(missing),
            "found": int(found),
            "empty": int(empty),
            "corrupt": int(corrupt),
            "message": str(message),
            "returned_label_count": None if verified_labels is None else int(len(verified_labels)),
            "image_shape": None if shape is None else list(shape),
        },
        "result": "ACCEPTED_WHOLE_IMAGE_AND_ALL_LABEL_ROWS" if corrupt == 0 and verified_labels is not None and len(verified_labels) == len(rows) else "REJECTED_OR_CHANGED",
        "source_safety": "verifier ran on temporary copies; original image and label were read-only",
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
