"""单图测试: 收紧 refine_cube_mask 膨胀条件, 进一步排除手指.

运行:
    conda activate cube_visualization
    python test/test_mask_strict.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(PROJECT_ROOT))

from core.pipeline.observation import FrameObservation
from test.module_a_detection.history.detector_yolo import YOLODetector
from core.module_b_segmentation.segmenter_hand import YOLOCubeSegmenter
from core.shared import refine_cube_mask


IMG_PATH = PROJECT_ROOT / "test/截屏2026-05-14 13.10.10.png"
KP_MODEL = PROJECT_ROOT / "models/keypoint_detection/keydetection.pt"
SEG_MODEL = PROJECT_ROOT / "models/segmentation/seg_best.pt"
OUT_DIR = PROJECT_ROOT / "test"


def _draw_mask_overlay(img_bgr, mask, color):
    overlay = img_bgr.copy()
    overlay[mask > 0] = color
    return cv2.addWeighted(overlay, 0.35, img_bgr, 0.65, 0)


def main():
    img_bgr = cv2.imread(str(IMG_PATH))
    if img_bgr is None:
        print(f"Image not found: {IMG_PATH}")
        sys.exit(1)

    img_gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    obs = FrameObservation(frame_id=0, image_bgr=img_bgr, image_gray=img_gray)

    detector = YOLODetector(str(KP_MODEL), conf_threshold=0.25, device="mps")
    segmenter = YOLOCubeSegmenter(str(SEG_MODEL), conf_threshold=0.25, device="mps")
    detector.process(obs)
    segmenter.process(obs)

    if obs.cube_mask is None:
        print("No cube mask")
        sys.exit(1)

    # (label, kwargs)
    configs = [
        ("default", {}),
        ("strict A", {"score_percentile": 10.0, "w_dist": 0.60, "w_color": 0.30}),
        ("strict B", {"score_percentile": 5.0, "w_dist": 0.80, "w_color": 0.20}),
        ("strict C", {"score_percentile": 2.0, "w_dist": 1.00, "w_color": 0.10}),
    ]

    panels = []
    for label, override in configs:
        kwargs = {
            "ring_radius": None,
            "corners_2d": obs.corners_2d,
            "return_debug": True,
        }
        kwargs.update(override)
        refined, dbg = refine_cube_mask(img_bgr, obs.cube_mask, obs.cube_bbox, **kwargs)
        vis = _draw_mask_overlay(img_bgr, refined, (80, 80, 255))
        if obs.cube_bbox is not None:
            x, y, w, h = obs.cube_bbox
            cv2.rectangle(vis, (x, y), (x + w, y + h), (0, 255, 255), 2)
        if obs.corners_2d is not None:
            for cx, cy in obs.corners_2d.astype(int):
                cv2.circle(vis, (cx, cy), 6, (0, 255, 255), 2)
        info = f"{label}  r={dbg.get('ring_radius', 'N/A')}"
        cv2.putText(vis, info, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 4)
        cv2.putText(vis, info, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        panels.append(vis)

    H = max(p.shape[0] for p in panels)
    W = max(p.shape[1] for p in panels)
    canvas = np.zeros((H, W * len(panels), 3), dtype=np.uint8)
    for i, p in enumerate(panels):
        h, w = p.shape[:2]
        canvas[:h, i * W:i * W + w] = p

    out_path = OUT_DIR / "mask_strict_comparison.jpg"
    cv2.imwrite(str(out_path), canvas, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
    print(f"Saved to: {out_path}")


if __name__ == "__main__":
    main()
