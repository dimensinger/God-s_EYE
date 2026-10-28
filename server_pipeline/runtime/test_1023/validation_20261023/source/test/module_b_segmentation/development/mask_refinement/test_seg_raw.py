"""单图测试: 展示 YOLO-seg 原始输出 mask (未经过 refine_cube_mask)。

运行:
    conda activate cube_visualization
    python test/test_seg_raw.py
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


IMG_PATH = PROJECT_ROOT / "test/截屏2026-05-14 13.10.10.png"
KP_MODEL = PROJECT_ROOT / "models/keypoint_detection/keydetection.pt"
SEG_MODEL = PROJECT_ROOT / "models/segmentation/seg_best.pt"
OUT_DIR = PROJECT_ROOT / "test"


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

    # 原始 mask 覆盖图
    overlay = img_bgr.copy()
    overlay[obs.cube_mask > 0] = (80, 80, 255)
    vis = cv2.addWeighted(overlay, 0.35, img_bgr, 0.65, 0)

    # bbox
    if obs.cube_bbox is not None:
        x, y, w, h = obs.cube_bbox
        cv2.rectangle(vis, (x, y), (x + w, y + h), (0, 255, 255), 2)

    # 关键点
    if obs.corners_2d is not None:
        for cx, cy in obs.corners_2d.astype(int):
            cv2.circle(vis, (cx, cy), 6, (0, 255, 255), 2)
    if obs.centers_2d is not None:
        for cx, cy in obs.centers_2d.astype(int):
            cv2.circle(vis, (cx, cy), 6, (255, 0, 0), 2)

    out_path = OUT_DIR / "seg_raw_output.jpg"
    cv2.imwrite(str(out_path), vis, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
    print(f"Saved to: {out_path}")

    # 也输出一个纯 mask 的灰度图方便观察边缘
    mask_vis = (obs.cube_mask > 0).astype(np.uint8) * 255
    mask_path = OUT_DIR / "seg_raw_mask_only.png"
    cv2.imwrite(str(mask_path), mask_vis)
    print(f"Mask only: {mask_path}")

    # 输出 mask 的轮廓图
    contour_vis = img_bgr.copy()
    contours, _ = cv2.findContours(mask_vis, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(contour_vis, contours, -1, (0, 255, 255), 2)
    contour_path = OUT_DIR / "seg_raw_contours.jpg"
    cv2.imwrite(str(contour_path), contour_vis, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
    print(f"Contours: {contour_path}")


if __name__ == "__main__":
    main()
