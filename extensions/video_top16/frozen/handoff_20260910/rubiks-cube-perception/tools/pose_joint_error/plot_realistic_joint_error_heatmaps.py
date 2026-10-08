"""Plot normalized real-vs-synthetic missing/extra spatial distributions."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from tools.pose_joint_error.generate_realistic_joint_error_500 import (
    KINDS,
    OLD_SPATIAL,
    coarse4,
    hist20,
    make_figure,
)


def read_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    lineage = read_jsonl(args.root / "error_lineage.jsonl")
    hidden = read_jsonl(args.root / "hidden_gt.jsonl")
    observations = read_jsonl(args.root / "observations.jsonl")
    old = json.loads(OLD_SPATIAL.read_text(encoding="utf-8"))

    generated_points = {
        f"{error}_{kind}": []
        for error in ("missing", "extra") for kind in KINDS
    }
    for trace, truth, observation in zip(lineage, hidden, observations):
        scene = truth["scene"]
        roi = np.asarray(observation["observed_roi_xyxy"], float)
        roi_size = np.maximum(roi[2:4] - roi[:2], 1.0)
        for kind, coordinates_key, visibility_key in (
            ("center", "centers_xy", "visible_centers"),
            ("vertex", "corners_xy", "visible_corners"),
        ):
            coordinates = np.asarray(scene[coordinates_key], float)
            visible = coordinates[np.asarray(scene[visibility_key], bool)].reshape(-1, 2)
            uv = (visible - roi[:2]) / roi_size
            detail = trace["kinds"][kind]
            for point_index in detail["missing_indices"]:
                generated_points[f"missing_{kind}"].append(uv[point_index].tolist())
            for matched in detail["matched"]:
                if float(matched["distance_px"]) <= 5.0:
                    continue
                point_uv = uv[int(matched["gt_index"])]
                residual_uv = np.asarray(matched["residual_full_px"], float) / roi_size
                generated_points[f"missing_{kind}"].append(point_uv.tolist())
                generated_points[f"extra_{kind}"].append((point_uv + residual_uv).tolist())
            generated_points[f"extra_{kind}"].extend(
                item["xy_roi_norm"] for item in detail["extras"]
            )

    real_maps = {}
    generated_maps = {}
    for kind in KINDS:
        real_maps[f"missing_{kind}"] = np.asarray(old[f"fn_gt_roi_{kind}"], float)
        real_maps[f"extra_{kind}"] = np.asarray(old[f"fp_pred_roi_{kind}"], float)
        generated_maps[f"missing_{kind}"] = hist20(generated_points[f"missing_{kind}"])
        generated_maps[f"extra_{kind}"] = hist20(generated_points[f"extra_{kind}"])

    make_figure(
        real_maps,
        generated_maps,
        args.root / "real_vs_generated_spatial_heatmaps.png",
    )
    make_figure(
        {key: coarse4(value) for key, value in real_maps.items()},
        {key: coarse4(value) for key, value in generated_maps.items()},
        args.root / "real_vs_generated_spatial_heatmaps_normalized_4x4.png",
    )


if __name__ == "__main__":
    main()
