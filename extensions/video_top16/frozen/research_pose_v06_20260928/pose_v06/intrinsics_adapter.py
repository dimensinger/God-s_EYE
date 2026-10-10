"""Express a rectified observation in the frozen reference camera's pixels.

The camera coordinate frame and all 3D pose parameters stay unchanged.  This
module changes only 2D observation coordinates and K before the existing
candidate selection and pose adjustment are called.
"""
from __future__ import annotations

from copy import deepcopy

import numpy as np


REFERENCE_K = [[1920.0, 0.0, 640.0], [0.0, 1920.0, 360.0], [0.0, 0.0, 1.0]]
REFERENCE_IMAGE_SIZE = [1280, 720]


def reference_observation(observation: dict) -> dict:
    """Return a copy whose pixels use the reference K, with the same 3D rays.

    Supported inputs are already rectified, zero-skew pinhole cameras at
    1280x720.  Pixel mapping is K_ref @ inv(K_input), applied to every 2D
    coordinate field, including detector boxes and duplicate flat point lists.
    Normalized point coordinates do not change under this positive diagonal
    affine map.  We update the recorded ROI side lengths accordingly.
    """
    if observation.get("image_size") != REFERENCE_IMAGE_SIZE:
        raise ValueError("Expected a rectified 1280x720 observation")
    distortion = np.asarray(observation.get("distortion_coefficients", []), dtype=float)
    if distortion.size and (not np.isfinite(distortion).all() or np.any(distortion != 0)):
        raise ValueError("Undistorted input required")
    camera = np.asarray(observation.get("K"), dtype=float)
    if camera.shape != (3, 3) or not np.isfinite(camera).all():
        raise ValueError("Expected a finite 3x3 camera matrix")
    if (camera[0, 0] <= 0 or camera[1, 1] <= 0
            or not np.allclose(camera[0, 1], 0, atol=1e-12)
            or not np.allclose(camera[1, 0], 0, atol=1e-12)
            or not np.allclose(camera[2], [0, 0, 1], atol=1e-12)):
        raise ValueError("Expected positive focal lengths and zero skew")
    if camera.tolist() == REFERENCE_K:
        return observation

    fx, fy, cx, cy = camera[0, 0], camera[1, 1], camera[0, 2], camera[1, 2]
    sx, sy = 1920.0 / fx, 1920.0 / fy
    tx, ty = 640.0 - sx * cx, 360.0 - sy * cy

    def point(xy):
        x, y = xy
        return [float(sx * x + tx), float(sy * y + ty)]

    def box(xyxy):
        x0, y0, x1, y1 = xyxy
        return [float(sx * x0 + tx), float(sy * y0 + ty),
                float(sx * x1 + tx), float(sy * y1 + ty)]

    out = deepcopy(observation)
    out["K"] = [row.copy() for row in REFERENCE_K]
    for name in ("vertices_xy", "centers_xy"):
        if name in out:
            out[name] = [point(xy) for xy in out[name]]
    for name in ("vertex_observations", "center_observations"):
        for item in out.get(name, []):
            item["xy_full"] = point(item["xy_full"])
            if "crop_side_x" in item:
                item["crop_side_x"] = float(sx * item["crop_side_x"])
            if "crop_side_y" in item:
                item["crop_side_y"] = float(sy * item["crop_side_y"])
    if out.get("observed_roi_xyxy") is not None:
        out["observed_roi_xyxy"] = box(out["observed_roi_xyxy"])
    for roi in out.get("observed_rois", []):
        for name in ("roi", "box_xyxy"):
            if name in roi:
                roi[name] = box(roi[name])
        for points in roi.get("points", {}).values():
            for item in points:
                item["xy_full"] = point(item["xy_full"])
                if "crop_side_x" in item:
                    item["crop_side_x"] = float(sx * item["crop_side_x"])
                if "crop_side_y" in item:
                    item["crop_side_y"] = float(sy * item["crop_side_y"])
    return out
