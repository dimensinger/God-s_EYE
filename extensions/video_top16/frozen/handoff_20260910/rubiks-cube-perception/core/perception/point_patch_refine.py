"""Bounded vertex refinement from original image pixels, without GT access.

Center points are not corners and are deliberately left unchanged.  A local
corner is only a proposal: this module does not establish cube identity, point
correspondence, visibility, or pose correctness.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import asdict, dataclass
import math
from typing import Mapping, Sequence

import cv2
import numpy as np


@dataclass(frozen=True)
class PatchRefineConfig:
    name: str
    window_radius: int
    max_shift_px: float
    damping: float = 1.0
    min_eigenvalue: float = 4.0
    min_eigen_ratio: float = 0.06
    max_iterations: int = 20
    epsilon_px: float = 0.01

    def validate(self):
        if (not self.name or self.window_radius not in (2, 3, 4, 5, 6)
                or not isinstance(self.max_iterations, int) or self.max_iterations < 1):
            raise ValueError("invalid patch refinement name, radius or iterations")
        values = (self.max_shift_px, self.damping, self.min_eigenvalue,
                  self.min_eigen_ratio, self.epsilon_px)
        if (not all(math.isfinite(v) for v in values) or self.max_shift_px <= 0
                or not 0 < self.damping <= 1 or self.min_eigenvalue < 0
                or not 0 < self.min_eigen_ratio <= 1 or self.epsilon_px <= 0):
            raise ValueError("invalid patch refinement bounds")


PREREGISTERED_CONFIGS = (
    PatchRefineConfig("corner_r3_cap2", 3, 2.0),
    PatchRefineConfig("corner_r5_cap4", 5, 4.0),
    PatchRefineConfig("corner_r5_cap4_half", 5, 4.0, damping=0.5),
)


def _structure(gray: np.ndarray, xy: np.ndarray, radius: int) -> tuple[float, float]:
    """Average gradient covariance in original-pixel intensity units."""
    size = 2 * radius + 3
    patch = cv2.getRectSubPix(gray, (size, size), tuple(map(float, xy)))
    gx = cv2.Sobel(patch, cv2.CV_32F, 1, 0, ksize=3, scale=1 / 8)[1:-1, 1:-1]
    gy = cv2.Sobel(patch, cv2.CV_32F, 0, 1, ksize=3, scale=1 / 8)[1:-1, 1:-1]
    tensor = np.array(((np.mean(gx * gx), np.mean(gx * gy)),
                       (np.mean(gx * gy), np.mean(gy * gy))), dtype=np.float64)
    eigenvalues = np.linalg.eigvalsh(tensor)
    small, large = max(0.0, float(eigenvalues[0])), max(0.0, float(eigenvalues[1]))
    return small, small / large if large else 0.0


def refine_points(original_image: np.ndarray, points: Sequence[Mapping],
                  config: PatchRefineConfig) -> tuple[list[dict], dict]:
    """Return the same variable-length proposals with bounded vertex updates.

    ``original_image`` must be the original decoded HD BGR/gray image and
    ``xy_full`` must use its pixel coordinates.  Only small unscaled patches are
    processed.  Scores/classes/ordering are preserved, and inputs are not
    mutated.  The returned trace states why a proposal was retained or moved.
    """
    config.validate()
    if (not isinstance(original_image, np.ndarray) or original_image.dtype != np.uint8
            or original_image.ndim not in (2, 3)
            or (original_image.ndim == 3 and original_image.shape[2] != 3)
            or min(original_image.shape[:2]) < 1):
        raise ValueError("original uint8 grayscale or BGR image is required")
    h, w = original_image.shape[:2]
    output, statuses = [], Counter()
    for point in points:
        kind = point.get("kind")
        xy = np.asarray(point.get("xy_full"), dtype=np.float64)
        score = float(point.get("confidence", float("nan")))
        if (kind not in ("center", "vertex") or xy.shape != (2,)
                or not np.isfinite(xy).all() or not math.isfinite(score) or not 0 <= score <= 1):
            raise ValueError("finite center/vertex original-image proposals are required")
        copied = {**point, "xy_full": xy.tolist()}
        trace = {"method": config.name, "status": "center_unchanged",
                 "input_xy_full": xy.tolist(), "applied_shift_px": 0.0}
        if kind == "vertex":
            # Include enough pixels for cornerSubPix's full search window and
            # gradient validation even at the largest accepted displacement.
            pad = config.window_radius + int(math.ceil(config.max_shift_px)) + 3
            ix, iy = math.floor(xy[0]), math.floor(xy[1])
            x0, y0, x1, y1 = ix - pad, iy - pad, ix + pad + 2, iy + pad + 2
            if x0 < 0 or y0 < 0 or x1 > w or y1 > h:
                trace["status"] = "insufficient_original_image_border"
            else:
                patch = original_image[y0:y1, x0:x1]
                gray = (cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY) if patch.ndim == 3
                        else np.ascontiguousarray(patch))
                local = xy - (x0, y0)
                eigenvalue, ratio = _structure(gray, local, config.window_radius)
                trace.update(initial_min_eigenvalue=eigenvalue, initial_eigen_ratio=ratio)
                if eigenvalue < config.min_eigenvalue or ratio < config.min_eigen_ratio:
                    trace["status"] = "weak_or_one_dimensional_gradient"
                else:
                    seed = local.astype(np.float32).reshape(1, 1, 2)
                    refined = cv2.cornerSubPix(gray, seed, (config.window_radius,) * 2, (-1, -1),
                                              (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_MAX_ITER,
                                               config.max_iterations, config.epsilon_px))
                    proposal = refined.reshape(2).astype(np.float64)
                    shift = float(np.linalg.norm(proposal - local))
                    trace["raw_shift_px"] = shift if math.isfinite(shift) else None
                    if not np.isfinite(proposal).all() or not math.isfinite(shift):
                        trace["status"] = "nonfinite_corner_result"
                    elif shift > config.max_shift_px:
                        trace["status"] = "raw_shift_exceeds_limit"
                    else:
                        eigenvalue, ratio = _structure(gray, proposal, config.window_radius)
                        trace.update(final_min_eigenvalue=eigenvalue, final_eigen_ratio=ratio)
                        if eigenvalue < config.min_eigenvalue or ratio < config.min_eigen_ratio:
                            trace["status"] = "refined_gradient_rejected"
                        else:
                            delta = (proposal - local) * config.damping
                            copied["xy_full"] = (xy + delta).tolist()
                            trace["applied_shift_px"] = float(np.linalg.norm(delta))
                            trace["status"] = "refined" if shift > 1e-5 else "unchanged_converged"
        copied["patch_refinement"] = trace
        statuses[trace["status"]] += 1
        output.append(copied)
    return output, {"configuration": asdict(config), "point_count": len(output),
                    "status_counts": dict(statuses), "original_image_hw": [h, w],
                    "teacher_or_gt_used": False, "centers_refined": False}
