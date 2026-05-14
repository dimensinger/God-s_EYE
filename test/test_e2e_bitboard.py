"""端到端颜色提取测试: label_color.MOV 3 帧 → A→B→C→D → 输出颜色网格与诊断图.

运行:
    conda activate cube_visualization
    python test/test_e2e_bitboard.py
"""
import sys
from pathlib import Path

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from core.types import FrameObservation
from core.modules.detector_yolo import YOLODetector
from core.modules.segmenter_hand import YOLOCubeSegmenter
from core.modules.geometry_pnp import solve_pose_v1, line_angle_bucket
from core.modules.bitboard_synthesizer import BitboardSynthesizer, COLOR_NAMES
from core.utils import (
    camera_matrix,
    model_edges_3d,
    refine_cube_mask,
    facelet_positions_with_morphology,
    facelet_uv_axes_with_morphology,
    project_facelet_polygon,
    visible_faces,
    FACELET_TO_FACE,
    FACE_NORMALS,
)

KP_MODEL = PROJECT_ROOT / "models/keypoint_detection/keydetection.pt"
SEG_MODEL = PROJECT_ROOT / "models/segmentation/seg_best.pt"
VIDEO_PATH = PROJECT_ROOT / "test/label_color.MOV"
OUT_DIR = PROJECT_ROOT / "test"
FRAME_INDICES = [600, 1500, 2400]

CANNY_LOW, CANNY_HIGH = 40, 140
HOUGH_THRESH, HOUGH_MAX_GAP = 25, 12
MIN_LINE_FRAC = 1.0 / 8

COLOR_ID_TO_BGR = {
    0: (255, 255, 255),
    1: (50, 240, 240),
    2: (60, 200, 60),
    3: (200, 90, 60),
    4: (80, 80, 255),
    5: (50, 165, 240),
    7: (100, 100, 100),
}

FACE_NAMES = ['U', 'R', 'F', 'D', 'L', 'B']
FACE_RANGES = [range(0, 9), range(9, 18), range(18, 27),
               range(27, 36), range(36, 45), range(45, 54)]


def extract_hough(img_bgr, cube_mask, cube_bbox, corners_2d=None):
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
    buckets = np.array([line_angle_bucket(s.astype(np.float64)) for s in segs], dtype=np.int32)
    return segs, buckets


def draw_facelet_colors(img, rvec, tvec, theta1_deg, theta2_deg, colors, K,
                        facelet_sample_pixels=None):
    vis = img.copy()
    H, W = vis.shape[:2]
    positions = facelet_positions_with_morphology('z', theta1_deg, theta2_deg)
    uv = facelet_uv_axes_with_morphology('z', theta1_deg, theta2_deg)
    R_mat, _ = cv2.Rodrigues(rvec)
    vis_faces_set = visible_faces(rvec)

    for i in range(54):
        face = FACELET_TO_FACE[i]
        if face not in vis_faces_set:
            continue
        n_cam = R_mat @ FACE_NORMALS[face]
        if n_cam[2] >= -1e-3:
            continue
        poly = project_facelet_polygon(positions[i], uv[i, 0], uv[i, 1], rvec, tvec, K)
        cx = int(np.mean(poly[:, 0]))
        cy = int(np.mean(poly[:, 1]))
        bgr = COLOR_ID_TO_BGR.get(colors[i], (100, 100, 100))
        cv2.polylines(vis, [np.int32(poly)], True, (255, 255, 255), 1, cv2.LINE_AA)
        if facelet_sample_pixels is not None and facelet_sample_pixels[i] is not None:
            px = facelet_sample_pixels[i]
            rows, cols = px[:, 0], px[:, 1]
            valid = (rows >= 0) & (rows < H) & (cols >= 0) & (cols < W)
            vis[rows[valid], cols[valid]] = bgr
        cv2.circle(vis, (cx, cy), 10, bgr, -1)
        cv2.circle(vis, (cx, cy), 12, (0, 0, 0), 2)
    return vis


def draw_mask_overlay(img, cube_mask):
    overlay = img.copy()
    if cube_mask is not None:
        overlay[cube_mask > 0] = (80, 80, 255)
    return cv2.addWeighted(overlay, 0.25, img, 0.75, 0)


def print_color_grid(colors):
    for fname, frange in zip(FACE_NAMES, FACE_RANGES):
        row = [COLOR_NAMES.get(colors[i], '?')[:1] for i in frange]
        print(f"  {fname}: {' '.join(row[0:3])} | {' '.join(row[3:6])} | {' '.join(row[6:9])}")


def process_frame(cap, frame_idx, detector, segmenter, synthesizer, K):
    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
    ret, img_bgr = cap.read()
    if not ret or img_bgr is None:
        return None
    H, W = img_bgr.shape[:2]
    img_gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    obs = FrameObservation(frame_id=frame_idx, image_bgr=img_bgr, image_gray=img_gray)

    detector.process(obs)
    if obs.cube_bbox is None:
        return None
    xb, yb, wb, hb = obs.cube_bbox
    if wb <= 0 or hb <= 0 or min(wb, hb) < 10:
        return None

    segmenter.process(obs)
    if obs.cube_mask is None:
        return None

    obs.cube_mask = refine_cube_mask(
        obs.image_bgr, obs.cube_mask, obs.cube_bbox, corners_2d=obs.corners_2d
    )

    hough_segs, hough_buckets = extract_hough(
        obs.image_bgr, obs.cube_mask, obs.cube_bbox, corners_2d=obs.corners_2d
    )

    sol = solve_pose_v1(
        obs.centers_2d, obs.corners_2d,
        hough_segs.astype(np.float64) if len(hough_segs) > 0 else None,
        hough_buckets if len(hough_buckets) > 0 else None,
        obs.cube_bbox, K,
        n_candidates=200, top_k=12, max_nfev=100,
        w_center=0.5, w_corner=1.0, w_bbox=0.5,
    )
    if sol['rvec'] is None:
        return None

    obs.rvec = sol['rvec']
    obs.tvec = sol['tvec']
    obs.axis = 'z'
    obs.theta1_deg = sol['theta1_deg']
    obs.theta2_deg = sol['theta2_deg']

    synthesizer.process(obs)
    return img_bgr, obs, sol, hough_segs


def visualize(img_bgr, obs, K):
    p1 = draw_mask_overlay(img_bgr, obs.cube_mask)
    p2 = draw_facelet_colors(img_bgr, obs.rvec, obs.tvec,
                              obs.theta1_deg, obs.theta2_deg,
                              obs.colors_array, K,
                              facelet_sample_pixels=obs.facelet_sample_pixels)
    p3 = img_bgr.copy()
    edges_3d, normals_3d = model_edges_3d('z', obs.theta1_deg, obs.theta2_deg)
    R_mat, _ = cv2.Rodrigues(obs.rvec)
    n_cam = normals_3d @ R_mat.T
    vis_mask = n_cam[:, 2] < -1e-3
    vis_idx = np.where(vis_mask)[0]
    if len(vis_idx) > 0:
        pts_3d = edges_3d[vis_idx].reshape(-1, 3)
        pts_2d, _ = cv2.projectPoints(pts_3d, obs.rvec, obs.tvec, K, None)
        edges_2d = pts_2d.reshape(-1, 2, 2)
        for (p1e, p2e) in edges_2d.astype(int):
            cv2.line(p3, tuple(p1e), tuple(p2e), (0, 0, 0), 1, cv2.LINE_AA)

    n_visible = sum(1 for c in obs.colors_array if c != 7)
    p4 = np.zeros_like(img_bgr)
    lines = [
        f"frame={obs.frame_id}",
        f"visible={n_visible}/54",
        f"theta=({obs.theta1_deg:+.1f},{obs.theta2_deg:+.1f})",
        "",
        "Color grid:",
    ]
    for fname, frange in zip(FACE_NAMES, FACE_RANGES):
        row = [COLOR_NAMES.get(obs.colors_array[i], '?')[:1] for i in frange]
        lines.append(f"  {fname}: {' '.join(row[0:3])} | {' '.join(row[3:6])} | {' '.join(row[6:9])}")
    y0 = 30
    for j, txt in enumerate(lines):
        y = y0 + j * 24
        cv2.putText(p4, txt, (15, y), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (40, 40, 40), 3)
        cv2.putText(p4, txt, (15, y), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (200, 200, 200), 1)

    def _label(img, text):
        cv2.putText(img, text, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 0), 4)
        cv2.putText(img, text, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2)
        return img

    p1 = _label(p1, "A / cube mask")
    p2 = _label(p2, "B / facelet colors")
    p3 = _label(p3, "C / solved edges")
    p4 = _label(p4, "D / HUD")

    H = max(p.shape[0] for p in (p1, p2, p3, p4))
    W = max(p.shape[1] for p in (p1, p2, p3, p4))
    grid = np.zeros((2 * H, 2 * W, 3), dtype=np.uint8)
    grid[:H, :W] = p1
    grid[:H, W:] = p2
    grid[H:, :W] = p3
    grid[H:, W:] = p4
    cv2.line(grid, (W, 0), (W, 2 * H), (255, 255, 255), 2)
    cv2.line(grid, (0, H), (2 * W, H), (255, 255, 255), 2)
    return grid


def main():
    cap = cv2.VideoCapture(str(VIDEO_PATH))
    if not cap.isOpened():
        print(f"Cannot open: {VIDEO_PATH}")
        sys.exit(1)

    H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    K = camera_matrix(W, H, focal_mm=13.0, sensor_h_mm=24.0)

    detector = YOLODetector(str(KP_MODEL), conf_threshold=0.25, device="mps")
    segmenter = YOLOCubeSegmenter(str(SEG_MODEL), conf_threshold=0.25, device="mps")
    synthesizer = BitboardSynthesizer(K, axis='z')

    for frame_idx in FRAME_INDICES:
        result = process_frame(cap, frame_idx, detector, segmenter, synthesizer, K)
        if result is None:
            print(f"[{frame_idx}] pipeline failed")
            continue
        img_bgr, obs, sol, hough_segs = result
        grid = visualize(img_bgr, obs, K)
        out_path = OUT_DIR / f"e2e_bitboard_frame{frame_idx}.jpg"
        cv2.imwrite(str(out_path), grid, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
        print(f"\n=== Frame {frame_idx} ===")
        print(f"  theta=({obs.theta1_deg:.2f}, {obs.theta2_deg:.2f})  cost={sol['cost']:.1f}")
        n_visible = sum(1 for c in obs.colors_array if c != 7)
        print(f"  visible facelets={n_visible}/54")
        print_color_grid(obs.colors_array)
        print(f"  bitboard: state_1={obs.cube_state['state_1']:#x}")
        print(f"            state_2={obs.cube_state['state_2']:#x}")
        print(f"            state_3={obs.cube_state['state_3']:#x}")
        print(f"  Saved: {out_path}")

    cap.release()


if __name__ == "__main__":
    main()
