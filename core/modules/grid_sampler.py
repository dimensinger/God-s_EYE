import cv2
import numpy as np
from pathlib import Path
from typing import Optional

from core.types import FrameObservation
from core.utils.cube_model import (
    FACE_NORMALS,
    FACELET_TO_FACE,
    facelet_positions_with_morphology,
    facelet_uv_axes_with_morphology,
    project_facelet_polygon,
)

# Move these utility functions from bitboard_synthesizer to here or keep them here
def get_lab_image(image_bgr: np.ndarray) -> np.ndarray:
    """BGR -> Standard CIELAB"""
    image_bgr_f32 = image_bgr.astype(np.float32) / 255.0
    return cv2.cvtColor(image_bgr_f32, cv2.COLOR_BGR2Lab)

def _kmeans2(data: np.ndarray, max_iter: int = 10) -> np.ndarray:
    """k-means k=2 on (N, D) data, returning labels (0/1)."""
    if len(data) < 2:
        return np.zeros(len(data), dtype=int)
    mean = np.mean(data, axis=0)
    std = np.std(data, axis=0) + 1e-6
    c1, c2 = mean - 0.5 * std, mean + 0.5 * std

    for _ in range(max_iter):
        d1 = np.linalg.norm(data - c1, axis=1)
        d2 = np.linalg.norm(data - c2, axis=1)
        labels = (d1 > d2).astype(int)
        mask0 = labels == 0
        mask1 = labels == 1
        if mask0.sum() == 0 or mask1.sum() == 0:
            break
        c1 = np.mean(data[mask0], axis=0)
        c2 = np.mean(data[mask1], axis=0)
    return labels

def sample_facelet_masked(
    image_bgr: np.ndarray,
    image_lab: np.ndarray,
    poly_pts_2d: np.ndarray,
    cube_mask: Optional[np.ndarray],
) -> tuple:
    """Sample LAB color from a projected facelet polygon using k-means k=2."""
    MIN_POLYGON_PIXELS = 5
    h, w = image_bgr.shape[:2]
    empty_px = np.zeros((0, 2), dtype=np.int32)

    # 1. polygon -> binary mask
    mask = np.zeros((h, w), dtype=np.uint8)
    cv2.fillPoly(mask, [np.int32(poly_pts_2d)], 255)

    # 2. intersect with cube_mask (remove hands/bg)
    if cube_mask is not None:
        mask = cv2.bitwise_and(mask, cube_mask)

    # 3. inset by 1px to avoid black plastic grid lines
    kernel = np.ones((3, 3), np.uint8)
    eroded = cv2.erode(mask, kernel, iterations=1)

    rows, cols = np.where(eroded == 255)
    n_total = len(rows)
    if n_total < MIN_POLYGON_PIXELS:
        return np.array([50.0, 0.0, 0.0], dtype=np.float32), 0.01, empty_px

    pixels_lab = image_lab[rows, cols]  # (N, 3)

    # 4. k-means k=2, take the largest cluster
    labels = _kmeans2(pixels_lab)
    count0 = int((labels == 0).sum())
    count1 = int((labels == 1).sum())
    dom_label = 0 if count0 >= count1 else 1
    dom_idx = np.where(labels == dom_label)[0]
    dom_pixels = pixels_lab[dom_idx]

    median_color = np.median(dom_pixels, axis=0).astype(np.float32)
    geom_conf = float(len(dom_pixels)) / float(n_total)

    sample_pixels = np.stack([rows[dom_idx], cols[dom_idx]], axis=1).astype(np.int32)
    return median_color, geom_conf, sample_pixels

class StickerGridSampler:
    """Milestone 4: Sticker Grid Sampler
    
    Samples visible sticker colors from correctly projected face grids.
    Does not assign final colors; outputs raw LAB evidence.
    """

    def __init__(self, K: np.ndarray, axis: str = 'z'):
        self.K = K.astype(np.float64)
        self.axis = axis
        self.AREA_FRAC_OF_BBOX = 0.01

    def process(self, obs: FrameObservation) -> None:
        """Sample LAB colors for all visible facelets in the frame."""
        if obs.grade not in ("A", "B", "C") or obs.rvec is None or obs.tvec is None:
            return

        rvec, tvec = obs.rvec, obs.tvec
        theta1 = obs.theta1_deg if obs.theta1_deg is not None else 0.0
        theta2 = obs.theta2_deg if obs.theta2_deg is not None else 0.0

        # Calculate facelet positions with morphology
        axis = obs.axis or self.axis
        positions = facelet_positions_with_morphology(axis, theta1, theta2)
        uv_axes = facelet_uv_axes_with_morphology(axis, theta1, theta2)

        R_in, _ = cv2.Rodrigues(rvec)
        bbox_area = float(obs.cube_bbox[2] * obs.cube_bbox[3]) if obs.cube_bbox is not None else 1.0
        
        # Determine visibility
        vis_mask = np.zeros(54, dtype=bool)
        for i in range(54):
            face = FACELET_TO_FACE[i]
            n_cam = R_in @ FACE_NORMALS[face]
            p_cam = R_in @ positions[i] + tvec.reshape(3)
            v_dir = -p_cam / np.linalg.norm(p_cam)
            eff_nz = float(np.dot(n_cam, v_dir))
            if eff_nz > 0:
                vis_mask[i] = True

        # Project polygons
        polys = [None] * 54
        for i in range(54):
            if vis_mask[i]:
                polys[i] = project_facelet_polygon(
                    positions[i], uv_axes[i, 0], uv_axes[i, 1],
                    rvec, tvec, self.K
                )

        h, w = obs.image_bgr.shape[:2]
        img_lab = get_lab_image(obs.image_bgr)
        
        flab = np.zeros((54, 3), dtype=np.float32)
        confs = np.zeros(54, dtype=np.float32)
        final_vis = np.zeros(54, dtype=bool)
        sample_px = [None] * 54

        for i in range(54):
            if not vis_mask[i] or polys[i] is None:
                continue
                
            poly = polys[i]
            if obs.cube_mask is not None:
                poly_mask = np.zeros((h, w), dtype=np.uint8)
                cv2.fillPoly(poly_mask, [np.int32(poly)], 255)
                poly_area = cv2.countNonZero(poly_mask)
                if poly_area == 0:
                    continue
                inter = cv2.bitwise_and(poly_mask, obs.cube_mask)
                inter_area = cv2.countNonZero(inter)
                
                if inter_area < 0.15 * poly_area:
                    continue
                if inter_area < self.AREA_FRAC_OF_BBOX * bbox_area:
                    continue
                    
                cx = int(np.mean(poly[:, 0]))
                cy = int(np.mean(poly[:, 1]))
                if not (0 <= cx < w and 0 <= cy < h and obs.cube_mask[cy, cx] > 0):
                    continue

            # Sample color
            color, conf, spx = sample_facelet_masked(
                obs.image_bgr, img_lab, poly, obs.cube_mask
            )
            flab[i] = color
            confs[i] = conf
            final_vis[i] = True
            sample_px[i] = spx

        # Store observations on the frame
        obs.facelet_lab = flab
        obs.facelet_confidences = confs
        obs.facelet_vis_mask = final_vis
        obs.facelet_sample_pixels = sample_px
