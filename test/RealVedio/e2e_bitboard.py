"""端到端测试: 视频帧 → YOLO检测 → 分割 → Hough边 → 位姿解算 → 颜色采样 → 位板可视化

抽取 IMG_1085.MOV 中间 3 帧, 跑完整 A→B→C→D 管线, 输出诊断图与 bitboard.
"""
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

import cv2
import numpy as np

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

# --- 模型路径 ---
KP_MODEL = PROJECT_ROOT / "models/keypoint_detection/keydetection.pt"
SEG_MODEL = PROJECT_ROOT / "models/segmentation/seg_best.pt"
OUT_DIR = Path(__file__).resolve().parent / "output_bitboard"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# --- 相机参数 (iPhone 15 Pro 超广角 13mm) ---
K = camera_matrix(1440, 1920, focal_mm=13.0, sensor_h_mm=24.0)
print(f"Camera matrix K:\n{K}")

# --- Hough 参数 ---
CANNY_LOW, CANNY_HIGH = 40, 140
HOUGH_THRESH, HOUGH_MAX_GAP = 25, 12
MIN_LINE_FRAC = 1.0 / 8

# --- 诊断图颜色 ---
COLOR_ID_TO_BGR = {
    0: (255, 255, 255),  # White
    1: (50, 240, 240),   # Yellow
    2: (60, 200, 60),    # Green
    3: (200, 90, 60),    # Blue
    4: (80, 80, 255),    # Red
    5: (50, 165, 240),   # Orange
    7: (100, 100, 100),  # Unknown
}


def extract_frames(video_path: Path, n_frames: int = 3):
    cap = cv2.VideoCapture(str(video_path))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    indices = [int(total * (i + 1) / (n_frames + 1)) for i in range(n_frames)]
    frames = []
    for idx in indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ret, frame = cap.read()
        if ret:
            frames.append((idx, frame))
    cap.release()
    return frames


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
    """在每个可见 facelet 的投影中心画对应颜色圆点, 画出四边形边界,
    并叠加实际参与主色估计的采样像素."""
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

        # 画四边形边界 (白色细线)
        cv2.polylines(vis, [np.int32(poly)], True, (255, 255, 255), 1, cv2.LINE_AA)

        # 叠加 Stage 1 实际采样像素 (小点, 1 px)
        if facelet_sample_pixels is not None and facelet_sample_pixels[i] is not None:
            px = facelet_sample_pixels[i]          # (n, 2) int32, (row, col)
            rows, cols = px[:, 0], px[:, 1]
            valid = (rows >= 0) & (rows < H) & (cols >= 0) & (cols < W)
            vis[rows[valid], cols[valid]] = bgr

        cv2.circle(vis, (cx, cy), 10, bgr, -1)
        cv2.circle(vis, (cx, cy), 12, (0, 0, 0), 2)

        # 小标签: facelet idx
        cv2.putText(vis, str(i), (cx + 8, cy), cv2.FONT_HERSHEY_SIMPLEX,
                    0.35, (0, 0, 0), 2)
        cv2.putText(vis, str(i), (cx + 8, cy), cv2.FONT_HERSHEY_SIMPLEX,
                    0.35, (255, 255, 255), 1)
    return vis


def draw_mask_overlay(img, cube_mask):
    if cube_mask is None:
        return img.copy()
    overlay = img.copy()
    overlay[cube_mask > 0] = (80, 80, 255)
    return cv2.addWeighted(overlay, 0.25, img, 0.75, 0)


def run_pipeline():
    detector = YOLODetector(str(KP_MODEL), conf_threshold=0.25, device="mps")
    segmenter = YOLOCubeSegmenter(str(SEG_MODEL), conf_threshold=0.25, device="mps")
    COLOR_STATS = Path(__file__).resolve().parents[1] / "color_analysis/mahal_params.json"
    synthesizer = BitboardSynthesizer(
        K, axis='z',
        color_stats_path=str(COLOR_STATS) if COLOR_STATS.exists() else None,
    )

    VIDEO = Path(__file__).parent / "IMG_1085.MOV"
    frames = extract_frames(VIDEO, n_frames=3)
    print(f"Extracted {len(frames)} frames from {VIDEO.name}")

    for idx, img_bgr in frames:
        H, W = img_bgr.shape[:2]
        img_gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
        obs = FrameObservation(frame_id=idx, image_bgr=img_bgr, image_gray=img_gray)

        # A: Detection
        detector.process(obs)
        print(f"\n=== Frame {idx} ===")
        print(f"  Detection: centers={len(obs.centers_2d) if obs.centers_2d is not None else 0}, "
              f"corners={len(obs.corners_2d) if obs.corners_2d is not None else 0}")

        if obs.cube_bbox is None:
            print("  No cube bbox, skip")
            continue

        # B: Segmentation
        segmenter.process(obs)
        if obs.cube_mask is None:
            print("  No cube mask, skip")
            continue
        print(f"  Seg mask pixels: {(obs.cube_mask > 0).sum()}")

        # B.5: Refine mask (expand YOLO-seg to cover actual cube surface)
        obs.cube_mask = refine_cube_mask(obs.image_bgr, obs.cube_mask, obs.cube_bbox, corners_2d=obs.corners_2d)
        print(f"  Refined mask pixels: {(obs.cube_mask > 0).sum()}")

        # E: Hough edges
        hough_segs, hough_buckets = extract_hough(obs.image_bgr, obs.cube_mask, obs.cube_bbox, corners_2d=obs.corners_2d)
        print(f"  Hough segments: {len(hough_segs)}")

        # C: Pose solving
        sol = solve_pose_v1(
            obs.centers_2d, obs.corners_2d,
            hough_segs.astype(np.float64) if len(hough_segs) > 0 else None,
            hough_buckets if len(hough_buckets) > 0 else None,
            obs.cube_bbox, K,
            n_candidates=200, top_k=12, max_nfev=100,
            w_center=0.5, w_corner=1.0, w_bbox=0.5,
        )

        if sol['rvec'] is None:
            print("  Solver FAILED")
            continue

        obs.rvec = sol['rvec']
        obs.tvec = sol['tvec']
        obs.axis = 'z'
        obs.theta1_deg = sol['theta1_deg']
        obs.theta2_deg = sol['theta2_deg']

        print(f"  Pose: theta=({obs.theta1_deg:.2f}, {obs.theta2_deg:.2f}), "
              f"cost={sol['cost']:.1f}")
        print(f"  rvec={obs.rvec.ravel().tolist()}")
        print(f"  tvec={obs.tvec.ravel().tolist()}")

        # D: Bitboard synthesis
        synthesizer.process(obs)
        colors = obs.colors_array
        cube_state = obs.cube_state

        # 统计可见面与颜色分布
        n_visible = sum(1 for c in colors if c != 7)
        print(f"  Bitboard: visible={n_visible}/54")
        print(f"    state_1={cube_state['state_1']:#x}")
        print(f"    state_2={cube_state['state_2']:#x}")
        print(f"    state_3={cube_state['state_3']:#x}")
        print(f"    thetas={cube_state['thetas']}")

        # 打印各面颜色 (3×3)
        face_names = ['U', 'R', 'F', 'D', 'L', 'B']
        face_ranges = [range(0, 9), range(9, 18), range(18, 27),
                       range(27, 36), range(36, 45), range(45, 54)]
        for fname, frange in zip(face_names, face_ranges):
            row_colors = [COLOR_NAMES.get(colors[i], '?')[:1] for i in frange]
            grid = [
                row_colors[0:3],
                row_colors[3:6],
                row_colors[6:9],
            ]
            print(f"    {fname}: {grid[0]} / {grid[1]} / {grid[2]}")

        # --- 可视化 ---
        p1 = draw_mask_overlay(img_bgr, obs.cube_mask)
        p2 = draw_facelet_colors(img_bgr, obs.rvec, obs.tvec,
                                  obs.theta1_deg, obs.theta2_deg, colors, K,
                                  facelet_sample_pixels=obs.facelet_sample_pixels)

        # Panel 3: 原图 + 投影网格线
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

        # Panel 4: HUD
        p4 = np.zeros_like(img_bgr)
        lines = [
            f"Frame {idx}  {W}x{H}",
            f"theta=({obs.theta1_deg:+.1f}, {obs.theta2_deg:+.1f})",
            f"visible={n_visible}/54",
            "",
            "Color grid:",
        ]
        for fname, frange in zip(face_names, face_ranges):
            row_colors = [COLOR_NAMES.get(colors[i], '?')[:1] for i in frange]
            lines.append(f"  {fname}: {' '.join(row_colors[0:3])} | {' '.join(row_colors[3:6])} | {' '.join(row_colors[6:9])}")
        y0 = 30
        for j, txt in enumerate(lines):
            y = y0 + j * 24
            cv2.putText(p4, txt, (15, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (40, 40, 40), 3)
            cv2.putText(p4, txt, (15, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)

        scale = 0.45
        panels = [cv2.resize(p, None, fx=scale, fy=scale) for p in (p1, p2, p3, p4)]
        Hh, Ww = panels[0].shape[:2]
        grid = np.zeros((2 * Hh, 2 * Ww, 3), dtype=np.uint8)
        grid[:Hh, :Ww] = panels[0]
        grid[:Hh, Ww:] = panels[1]
        grid[Hh:, :Ww] = panels[2]
        grid[Hh:, Ww:] = panels[3]
        cv2.line(grid, (Ww, 0), (Ww, 2 * Hh), (255, 255, 255), 2)
        cv2.line(grid, (0, Hh), (2 * Ww, Hh), (255, 255, 255), 2)

        out_path = OUT_DIR / f"bitboard_{idx:03d}.jpg"
        cv2.imwrite(str(out_path), grid, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
        print(f"  -> {out_path}")


if __name__ == "__main__":
    run_pipeline()
