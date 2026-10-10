"""Read-only numerical audit of the frozen continuous pose library."""

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, "D:/Projects/other/GodsEye/handoff_20260910/rubiks-cube-perception")
from core.metrics.facelet_geometry import build_facelet_geometry


LIBRARY = Path("D:/Projects/other/GodsEye/research_pose_v0421_20260927/artifacts/20260927_run001/S5_continuous_full/Msobol294912")
OUTPUT = Path(__file__).resolve().parent / "library_audit.json"


def main():
    core = np.load(LIBRARY / "core.npy", mmap_mode="r")
    xy = np.load(LIBRARY / "xy.npy", mmap_mode="r")
    mask = np.load(LIBRARY / "mask.npy", mmap_mode="r")
    result = {
        "library": str(LIBRARY),
        "count": len(core),
        "shapes": {"core": list(core.shape), "xy": list(xy.shape), "mask": list(mask.shape)},
        "nonfinite_core": 0,
        "nonfinite_visible_xy": 0,
        "visible_points": 0,
        "minimum_wide_image_margin_px": float("inf"),
        "maximum_absolute_normalized_coordinate": 0.0,
        "hidden_xy_nonzero": 0,
        "distance_min": float(np.min(core[:, 3])),
        "distance_max": float(np.max(core[:, 3])),
    }
    base_norms = np.linalg.norm(build_facelet_geometry(active_axis="z").corners_model.reshape(-1, 3), axis=1)
    rng = np.random.default_rng(2026092752)
    sampled = np.r_[0, len(core) - 1, rng.choice(len(core), 62, replace=False)]
    result["base_model_max_radius"] = float(np.max(base_norms))
    result["sampled_max_model_radius"] = 0.0
    result["sampled_max_per_corner_radius_change"] = 0.0
    for index in sampled:
        angles = core[int(index), 4:6]
        corners = build_facelet_geometry(
            active_axis="z",
            positive_layer_angle_deg=float(np.degrees(angles[0])),
            negative_layer_angle_deg=float(np.degrees(angles[1])),
        ).corners_model.reshape(-1, 3)
        norms = np.linalg.norm(corners, axis=1)
        result["sampled_max_model_radius"] = max(result["sampled_max_model_radius"], float(np.max(norms)))
        result["sampled_max_per_corner_radius_change"] = max(
            result["sampled_max_per_corner_radius_change"], float(np.max(np.abs(norms - base_norms)))
        )
    for start in range(0, len(core), 8192):
        stop = min(start + 8192, len(core))
        c = np.asarray(core[start:stop])
        p = np.asarray(xy[start:stop])
        v = np.asarray(mask[start:stop])
        result["nonfinite_core"] += int(np.sum(~np.isfinite(c)))
        result["nonfinite_visible_xy"] += int(np.sum(~np.isfinite(p)[v]))
        result["visible_points"] += int(np.sum(v))
        result["hidden_xy_nonzero"] += int(np.sum(np.any(p[~v] != 0, axis=-1)))
        if np.any(v):
            shown = p[v]
            result["maximum_absolute_normalized_coordinate"] = max(
                result["maximum_absolute_normalized_coordinate"], float(np.max(np.abs(shown)))
            )
            wide = shown * 1920.0 + 8192.0
            margin = np.minimum(wide, 16384.0 - wide)
            result["minimum_wide_image_margin_px"] = min(
                result["minimum_wide_image_margin_px"], float(np.min(margin))
            )
    OUTPUT.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
