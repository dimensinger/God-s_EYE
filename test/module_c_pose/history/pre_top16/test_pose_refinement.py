# 历史诊断：旧检测器/旧姿态流程，仅用于复现实验。当前主管线统一使用run.py。
"""测试硬对应 LM 精化: 用 label_color.MOV 第一帧跑端到端并输出诊断图.

运行:
    conda activate cube_visualization
    python test/test_pose_refinement.py
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(PROJECT_ROOT))

from core.pipeline.observation import FrameObservation
from test.module_a_detection.history.detector_yolo import YOLODetector
from core.module_b_segmentation.segmenter_hand import YOLOCubeSegmenter
from core.module_c_pose.geometry_pnp import solve_pose_v1
from core.shared import (
    camera_matrix,
    refine_cube_mask,
    CENTERS_3D,
    get_dynamic_corners,
    model_edges_3d,
    visible_faces,
)

# 复用 end_to_end 的 hough 参数
CANNY_LOW, CANNY_HIGH = 40, 140
HOUGH_THRESH, HOUGH_MAX_GAP = 25, 12
MIN_LINE_FRAC = 1.0 / 8

KP_MODEL = PROJECT_ROOT / "models/keypoint_detection/keydetection.pt"
SEG_MODEL = PROJECT_ROOT / "models/segmentation/seg_best.pt"
VIDEO_PATH = PROJECT_ROOT / "test/label_color.MOV"
OUT_DIR = PROJECT_ROOT / "test"
FRAME_INDICES = [600, 1500, 2400]  # 均匀分布的 3 帧


def extract_hough(img_bgr, cube_mask, cube_bbox, corners_2d=None):
    """提取 hough 线段 (复用 end_to_end 逻辑)."""
    refined = refine_cube_mask(img_bgr, cube_mask, cube_bbox, corners_2d=corners_2d)
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    masked_gray = np.where(refined > 0, gray, 0).astype(np.uint8)
    edges = cv2.Canny(masked_gray, CANNY_LOW, CANNY_HIGH)
    inner = cv2.erode(refined, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
    edges[inner == 0] = 0
    x, y, w, h = cube_bbox
    min_len = max(20, int(min(w, h) * MIN_LINE_FRAC))
    lines = cv2.HoughLinesP(edges, rho=1, theta=np.pi / 180, threshold=HOUGH_THRESH,
                            minLineLength=min_len, maxLineGap=HOUGH_MAX_GAP)
    if lines is None:
        return np.empty((0, 4), dtype=np.int32), np.array([], dtype=np.int32)
    segs = lines.reshape(-1, 4)
    buckets = np.array([
        int((math.atan2(float(s[3] - s[1]), float(s[2] - s[0])) % math.pi) / (math.pi / 8))
        for s in segs
    ], dtype=np.int32)
    return segs, buckets


def project_solution(img_bgr, rvec, tvec, theta1_deg, theta2_deg, K):
    """投影模型边到图像, 返回叠加黑色细线的图."""
    vis = img_bgr.copy()
    edges_3d, normals_3d = model_edges_3d('z', theta1_deg, theta2_deg)
    R_mat, _ = cv2.Rodrigues(rvec)
    n_cam = normals_3d @ R_mat.T
    vis_mask = n_cam[:, 2] < -1e-3
    if not vis_mask.any():
        return vis
    pts_3d = edges_3d[vis_mask].reshape(-1, 3)
    pts_2d, _ = cv2.projectPoints(pts_3d, rvec, tvec, K, None)
    pts_2d = pts_2d.reshape(-1, 2, 2)
    for p1, p2 in pts_2d:
        x1, y1 = int(round(p1[0])), int(round(p1[1]))
        x2, y2 = int(round(p2[0])), int(round(p2[1]))
        cv2.line(vis, (x1, y1), (x2, y2), (0, 0, 0), 1, cv2.LINE_AA)
    return vis


def draw_keypoints(img, obs):
    """画出 YOLO 检测到的 centers 和 corners."""
    vis = img.copy()
    if obs.centers_2d is not None:
        for cx, cy in obs.centers_2d.astype(int):
            cv2.circle(vis, (cx, cy), 6, (0, 255, 0), -1)
            cv2.circle(vis, (cx, cy), 8, (0, 0, 0), 2)
    if obs.corners_2d is not None:
        for cx, cy in obs.corners_2d.astype(int):
            cv2.circle(vis, (cx, cy), 5, (0, 140, 255), -1)
            cv2.circle(vis, (cx, cy), 7, (0, 0, 0), 2)
    return vis


def draw_mask(img, cube_mask, refined_mask, cube_bbox):
    """画出 mask 覆盖."""
    vis = img.copy()
    overlay = vis.copy()
    overlay[cube_mask > 0] = (80, 80, 255)
    vis = cv2.addWeighted(overlay, 0.25, vis, 0.75, 0)
    extra = (refined_mask > 0) & (cube_mask == 0)
    overlay = vis.copy()
    overlay[extra] = (80, 255, 80)
    vis = cv2.addWeighted(overlay, 0.35, vis, 0.65, 0)
    if cube_bbox is not None:
        x, y, w, h = cube_bbox
        cv2.rectangle(vis, (x, y), (x + w, y + h), (0, 255, 255), 2)
    return vis


def draw_hough(img, hough_segs):
    vis = img.copy()
    for seg in hough_segs:
        x1, y1, x2, y2 = seg.astype(int)
        cv2.line(vis, (x1, y1), (x2, y2), (140, 140, 140), 1, cv2.LINE_AA)
    return vis


def make_grid(panels):
    H = max(p.shape[0] for p in panels)
    W = max(p.shape[1] for p in panels)
    grid = np.zeros((2 * H, 2 * W, 3), dtype=np.uint8)
    for i, p in enumerate(panels):
        h, w = p.shape[:2]
        y = (i // 2) * H
        x = (i % 2) * W
        grid[y:y + h, x:x + w] = p
    cv2.line(grid, (W, 0), (W, 2 * H), (255, 255, 255), 2)
    cv2.line(grid, (0, H), (2 * W, H), (255, 255, 255), 2)
    return grid


def process_frame(cap, frame_idx, detector, segmenter):
    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
    ret, img_bgr = cap.read()
    if not ret or img_bgr is None:
        return None, None

    H, W = img_bgr.shape[:2]
    img_gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    obs = FrameObservation(frame_id=frame_idx, image_bgr=img_bgr, image_gray=img_gray)

    detector.process(obs)
    segmenter.process(obs)

    if obs.cube_bbox is None or obs.cube_mask is None:
        return None, None
    xb, yb, wb, hb = obs.cube_bbox
    if wb <= 0 or hb <= 0 or min(wb, hb) < 10:
        return None, None

    obs.cube_mask = refine_cube_mask(
        obs.image_bgr, obs.cube_mask, obs.cube_bbox, corners_2d=obs.corners_2d
    )

    hough_segs, hough_buckets = extract_hough(
        obs.image_bgr, obs.cube_mask, obs.cube_bbox, corners_2d=obs.corners_2d
    )

    K = camera_matrix(W, H, focal_mm=13.0, sensor_h_mm=24.0)
    sol = solve_pose_v1(
        obs.centers_2d, obs.corners_2d,
        hough_segs.astype(np.float64) if len(hough_segs) > 0 else None,
        hough_buckets if len(hough_buckets) > 0 else None,
        obs.cube_bbox, K,
        n_candidates=200, top_k=12,
        w_center=0.5, w_corner=1.0, w_edge=1.0, w_bbox=0.5,
    )
    return img_bgr, obs, hough_segs, sol, K


def visualize_frame(img_bgr, obs, hough_segs, sol, K):
    p1 = draw_keypoints(img_bgr, obs)
    p2 = draw_mask(img_bgr, obs.cube_mask, obs.cube_mask, obs.cube_bbox)
    p3 = draw_hough(img_bgr, hough_segs)

    if sol['rvec'] is not None:
        p4 = project_solution(
            img_bgr, sol['rvec'], sol['tvec'],
            sol['theta1_deg'], sol['theta2_deg'], K
        )
        p4 = draw_keypoints(p4, obs)
    else:
        p4 = img_bgr.copy()
        cv2.putText(p4, "SOLVE FAILED", (40, 80),
                    cv2.FONT_HERSHEY_SIMPLEX, 2.0, (0, 0, 255), 4)

    def _label(img, text):
        cv2.putText(img, text, (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 0), 4)
        cv2.putText(img, text, (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2)
        return img

    p1 = _label(p1, "A / YOLO detections")
    p2 = _label(p2, "B / cube mask")
    p3 = _label(p3, f"C / hough lines ({len(hough_segs)})")
    if sol['rvec'] is not None:
        info = f"D / solved  theta=({sol['theta1_deg']:.1f},{sol['theta2_deg']:.1f}) cost={sol['cost']:.1f}"
    else:
        info = "D / solved  FAILED"
    p4 = _label(p4, info)

    return make_grid([p1, p2, p3, p4])


def main():
    cap = cv2.VideoCapture(str(VIDEO_PATH))
    if not cap.isOpened():
        print(f"Cannot open video: {VIDEO_PATH}")
        sys.exit(1)

    detector = YOLODetector(str(KP_MODEL), conf_threshold=0.25, device="mps")
    segmenter = YOLOCubeSegmenter(str(SEG_MODEL), conf_threshold=0.25, device="mps")

    for frame_idx in FRAME_INDICES:
        result = process_frame(cap, frame_idx, detector, segmenter)
        if result[0] is None:
            print(f"[{frame_idx}] detection failed, skip")
            continue
        img_bgr, obs, hough_segs, sol, K = result
        grid = visualize_frame(img_bgr, obs, hough_segs, sol, K)
        out_path = OUT_DIR / f"pose_refinement_frame{frame_idx}.jpg"
        cv2.imwrite(str(out_path), grid, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
        print(f"Saved: {out_path}")
        if sol['rvec'] is not None:
            print(f"  rvec=({sol['rvec'][0,0]:.3f},{sol['rvec'][1,0]:.3f},{sol['rvec'][2,0]:.3f})")
            print(f"  tvec=({sol['tvec'][0,0]:.1f},{sol['tvec'][1,0]:.1f},{sol['tvec'][2,0]:.1f})")
            print(f"  theta=({sol['theta1_deg']:.2f}, {sol['theta2_deg']:.2f})  cost={sol['cost']:.1f}")
        else:
            print("  solve_pose_v1 returned FAILED")

    cap.release()


if __name__ == "__main__":
    main()
