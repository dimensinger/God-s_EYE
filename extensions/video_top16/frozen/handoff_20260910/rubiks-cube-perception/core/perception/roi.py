"""Original pixel-centre coordinates and an explicit resize/letterbox map.

The new small-model path uses OpenCV's half-pixel resize convention. Historical
Ultralytics box coordinates have a separate transform and must not be mixed in.
"""
from __future__ import annotations
from dataclasses import dataclass
import math
import numpy as np


@dataclass(frozen=True)
class RoiTransform:
    full_hw: tuple[int, int]
    crop_xyxy: tuple[int, int, int, int]
    input_hw: tuple[int, int]
    resized_hw: tuple[int, int]
    pad_xy: tuple[int, int]

    @property
    def full_to_input(self):
        x0, y0, x1, y1 = self.crop_xyxy
        sy, sx = self.resized_hw[0]/(y1-y0), self.resized_hw[1]/(x1-x0)
        px, py = self.pad_xy
        return np.array([[sx, 0, px-sx*x0+(sx-1)/2], [0, sy, py-sy*y0+(sy-1)/2], [0, 0, 1]], dtype=np.float64)

    @property
    def input_to_full(self):
        forward = self.full_to_input
        sx, sy = forward[0, 0], forward[1, 1]
        return np.array([[1/sx, 0, -forward[0, 2]/sx], [0, 1/sy, -forward[1, 2]/sy], [0, 0, 1]])

    def map_points(self, points, inverse=False):
        points = np.asarray(points, dtype=np.float64)
        if points.shape[-1:] != (2,) or not np.isfinite(points).all():
            raise ValueError("points must be finite (...,2)")
        transform = self.input_to_full if inverse else self.full_to_input
        return points @ transform[:2, :2].T + transform[:2, 2]

    def map_covariance(self, covariance, inverse=False):
        cov = np.asarray(covariance, dtype=np.float64)
        if cov.shape[-2:] != (2, 2) or not np.isfinite(cov).all():
            raise ValueError("covariance must be finite (...,2,2)")
        jac = (self.input_to_full if inverse else self.full_to_input)[:2, :2]
        return jac @ cov @ jac.T

    def prepare(self, image, border=114):
        import cv2
        if image.shape[:2] != self.full_hw or image.ndim != 3 or image.shape[2] != 3 or image.dtype != np.uint8:
            raise ValueError("expected original uint8 HWC BGR image")
        x0, y0, x1, y1 = self.crop_xyxy
        rh, rw = self.resized_hw
        px, py = self.pad_xy
        result = np.full((*self.input_hw, 3), border, dtype=np.uint8)
        result[py:py+rh, px:px+rw] = cv2.resize(image[y0:y1, x0:x1], (rw, rh), interpolation=cv2.INTER_LINEAR)
        return np.ascontiguousarray(result[:, :, ::-1].transpose(2, 0, 1), dtype=np.float32)/255

    def restore_probability(self, probability):
        """Restore within the cropped ROI only; outside it is unknown (NaN)."""
        import cv2
        probability = np.asarray(probability, dtype=np.float32)
        if probability.ndim != 2 or not np.isfinite(probability).all():
            raise ValueError("probability must be a finite 2D array")
        h, w = self.input_hw
        if probability.shape != (h, w):
            probability = cv2.resize(probability, (w, h), interpolation=cv2.INTER_LINEAR)
        px, py = self.pad_xy
        rh, rw = self.resized_hw
        x0, y0, x1, y1 = self.crop_xyxy
        restored = cv2.resize(probability[py:py+rh, px:px+rw], (x1-x0, y1-y0), interpolation=cv2.INTER_LINEAR)
        if (x0, y0, x1, y1) == (0, 0, self.full_hw[1], self.full_hw[0]):
            # This newly owned array already covers the image. Allocating an
            # additional HD NaN image and then copying it adds no information.
            return restored
        result = np.full(self.full_hw, np.nan, dtype=np.float32)
        result[y0:y1, x0:x1] = restored
        return result

    def to_dict(self):
        return {"full_hw": self.full_hw, "crop_xyxy": self.crop_xyxy, "input_hw": self.input_hw,
                "resized_hw": self.resized_hw, "pad_xy": self.pad_xy,
                "full_to_input": self.full_to_input.tolist(), "pixel_convention": "opencv_resize_half_pixel", "interpolation": "linear"}


def make_roi_transform(full_hw, input_hw=(192, 192), roi_xyxy=None):
    h, w = map(int, full_hw)
    ih, iw = map(int, input_hw)
    if min(h, w, ih, iw) <= 0:
        raise ValueError("dimensions must be positive")
    if roi_xyxy is None:
        roi_xyxy = (0, 0, w, h)
    if len(roi_xyxy) != 4 or not np.isfinite(roi_xyxy).all():
        raise ValueError("ROI must have four finite coordinates")
    x0, y0 = max(0, math.floor(roi_xyxy[0])), max(0, math.floor(roi_xyxy[1]))
    x1, y1 = min(w, math.ceil(roi_xyxy[2])), min(h, math.ceil(roi_xyxy[3]))
    if x1 <= x0 or y1 <= y0:
        raise ValueError("ROI has no image intersection")
    scale = min(iw/(x1-x0), ih/(y1-y0))
    rw, rh = max(1, round((x1-x0)*scale)), max(1, round((y1-y0)*scale))
    return RoiTransform((h, w), (x0, y0, x1, y1), (ih, iw), (rh, rw), ((iw-rw)//2, (ih-rh)//2))
