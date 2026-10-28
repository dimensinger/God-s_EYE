"""端到端测试: 视频帧 → YOLO检测 → 分割精修 → Hough边提取 → 位姿解算 → 可视化诊断

相机: iPhone 15 Pro 超广角 13mm f/2.2
视频尺寸: 1440×1920 (竖屏)
"""
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

import math
import cv2
import numpy as np

from core.types import FrameObservation
from core.modules.detector_yolo import YOLODetector
from core.modules.segmenter_hand import YOLOCubeSegmenter
from core.modules.geometry_pnp import solve_pose_v1, line_angle_bucket
from core.utils import (
    camera_matrix,
    get_dynamic_corners,
    CENTERS_3D,
    model_edges_3d,
    refine_cube_mask,
)

# --- 模型路径 ---
KP_MODEL = PROJECT_ROOT / "models/keypoint_detection/keydetection.pt"
SEG_MODEL = PROJECT_ROOT / "models/segmentation/seg_best.pt"
OUT_DIR = Path(__file__).resolve().parent / "output"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# --- 相机参数 (iPhone 15 Pro 超广角) ---
# 等效焦距 13mm, 参照全画幅 24mm 传感器高度
K = camera_matrix(1440, 1920, focal_mm=13.0, sensor_h_mm=24.0)
print(f"Camera matrix K:\n{K}")

# --- Hough 参数 (与 test_edge_lines_v2.py 一致) ---
CANNY_LOW = 40
CANNY_HIGH = 140
HOUGH_THRESH = 25
HOUGH_MAX_GAP = 12
MIN_LINE_FRAC = 1.0 / 8
INTERSECTION_TAU_PX = 20

# --- 颜色 ---
FACE_BGR = {
    'U': (255, 255, 255), 'D': (50, 240, 240),
    'F': (60, 200, 60),  'B': (200, 90, 60),
    'L': (50, 165, 240), 'R': (80, 80, 255),
}


def canny_within_mask(image_bgr: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """只在 mask 内做 Canny。"""
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    masked_gray = np.where(mask > 0, gray, 0).astype(np.uint8)
    edges = cv2.Canny(masked_gray, CANNY_LOW, CANNY_HIGH)
    inner = cv2.erode(mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
    edges[inner == 0] = 0
    return edges


def hough_segments(edges: np.ndarray, min_line_length: int) -> np.ndarray:
    lines = cv2.HoughLinesP(
        edges, rho=1, theta=np.pi / 180,
        threshold=HOUGH_THRESH,
        minLineLength=min_line_length,
        maxLineGap=HOUGH_MAX_GAP,
    )
    if lines is None:
        return np.empty((0, 4), dtype=np.int32)
    return lines.reshape(-1, 4)


def extract_edges(obs: FrameObservation) -> tuple:
    """从精修 mask 提取 Hough 线段和方向桶."""
    refined = refine_cube_mask(obs.image_bgr, obs.cube_mask, obs.cube_bbox, corners_2d=obs.corners_2d)
    x, y, w, h = obs.cube_bbox
    bbox_short = min(w, h)
    min_line_len = max(20, int(bbox_short * MIN_LINE_FRAC))
    edges = canny_within_mask(obs.image_bgr, refined)
    segs = hough_segments(edges, min_line_len)
    if len(segs):
        buckets = np.array([line_angle_bucket(s.astype(np.float64)) for s in segs], dtype=np.int32)
    else:
        buckets = np.array([], dtype=np.int32)
    return refined, segs, buckets, edges


def project_model_for_vis(rvec, tvec, theta1_deg, theta2_deg, K):
    """为可视化投影模型点: centers, corners, edges."""
    # centers (6 个面中心是静态的, 不随层旋转移动)
    centers_2d, _ = cv2.projectPoints(CENTERS_3D, rvec, tvec, K, None)
    centers_2d = centers_2d.reshape(-1, 2)

    # center visibility: face normal points toward camera
    R_mat, _ = cv2.Rodrigues(rvec)
    face_normals = np.array([[0,0,1],[0,0,-1],[1,0,0],[-1,0,0],[0,-1,0],[0,1,0]], dtype=np.float64)
    n_cam = face_normals @ R_mat.T
    visible_center_mask = n_cam[:, 2] < -0.05  # 背朝镜头的不要画

    # corners
    corners_3d = get_dynamic_corners('z', theta1_deg, theta2_deg)
    corners_2d, _ = cv2.projectPoints(corners_3d, rvec, tvec, K, None)
    corners_2d = corners_2d.reshape(-1, 2)

    # edges (只投影 visible 的)
    edges_3d, normals_3d = model_edges_3d('z', theta1_deg, theta2_deg)
    n_cam = normals_3d @ R_mat.T
    visible_mask = n_cam[:, 2] < -1e-3
    vis_idx = np.where(visible_mask)[0]
    if len(vis_idx) > 0:
        pts_3d = edges_3d[vis_idx].reshape(-1, 3)
        pts_2d, _ = cv2.projectPoints(pts_3d, rvec, tvec, K, None)
        edges_2d = pts_2d.reshape(-1, 2, 2)
    else:
        edges_2d = np.empty((0, 2, 2))

    return centers_2d, corners_2d, edges_2d, visible_center_mask


def draw_observations(img, obs):
    """画出 YOLO 检测结果."""
    vis = img.copy()
    if obs.cube_bbox is not None:
        x, y, w, h = obs.cube_bbox
        cv2.rectangle(vis, (x, y), (x + w, y + h), (0, 255, 255), 2)
    if obs.centers_2d is not None:
        for (cx, cy) in obs.centers_2d.astype(int):
            cv2.circle(vis, (cx, cy), 6, (0, 255, 0), -1)
            cv2.circle(vis, (cx, cy), 8, (0, 0, 0), 2)
    if obs.corners_2d is not None:
        for (cx, cy) in obs.corners_2d.astype(int):
            cv2.circle(vis, (cx, cy), 5, (0, 140, 255), -1)
            cv2.circle(vis, (cx, cy), 7, (0, 0, 0), 2)
    return vis


def draw_solution(img, centers_2d, corners_2d, edges_2d, visible_center_mask=None):
    """画出解算结果的投影."""
    vis = img.copy()
    # edges — 黑色粗线
    for (p1, p2) in edges_2d:
        x1, y1 = int(p1[0]), int(p1[1])
        x2, y2 = int(p2[0]), int(p2[1])
        cv2.line(vis, (x1, y1), (x2, y2), (0, 0, 0), 2)
    # corners
    for (cx, cy) in corners_2d.astype(int):
        cv2.circle(vis, (cx, cy), 5, (0, 80, 255), -1)
        cv2.circle(vis, (cx, cy), 7, (255, 255, 255), 1)
    # centers — 只画可见的
    for i, (cx, cy) in enumerate(centers_2d.astype(int)):
        if visible_center_mask is not None and not visible_center_mask[i]:
            continue
        cv2.circle(vis, (cx, cy), 6, (0, 255, 0), -1)
        cv2.circle(vis, (cx, cy), 8, (255, 255, 255), 1)
    return vis


def draw_mask_panel(img, cube_mask, refined_mask, cube_bbox):
    """Segmentation 遮罩可视化面板: 原始 mask + 精修 mask 叠加."""
    vis = img.copy()
    # 原始 mask 用半透明红色
    overlay_orig = vis.copy()
    overlay_orig[cube_mask > 0] = (80, 80, 255)
    vis = cv2.addWeighted(overlay_orig, 0.25, vis, 0.75, 0)

    # 精修 mask 多出来的部分用半透明绿色
    extra = (refined_mask > 0) & (cube_mask == 0)
    overlay_extra = vis.copy()
    overlay_extra[extra] = (80, 255, 80)
    vis = cv2.addWeighted(overlay_extra, 0.35, vis, 0.65, 0)

    # bbox 边框
    if cube_bbox is not None:
        x, y, w, h = cube_bbox
        cv2.rectangle(vis, (x, y), (x + w, y + h), (0, 255, 255), 2)

    y0 = 30
    for i, txt in enumerate([
        "panel C / segmentation mask",
        "red = YOLO-seg original",
        "green = refine_cube_mask grown",
    ]):
        y = y0 + i * 28
        cv2.putText(vis, txt, (12, y), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (40, 40, 40), 3)
        cv2.putText(vis, txt, (12, y), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (220, 220, 220), 1)
    return vis


def draw_hud(img, obs, sol, centers_2d, corners_2d, hough_segs):
    """HUD 文本面板."""
    vis = np.zeros_like(img)
    lines = [
        "End-to-End Diagnostic HUD",
        "",
        f"frame_id = {obs.frame_id}",
        f"image = {obs.image_bgr.shape[1]}x{obs.image_bgr.shape[0]}",
        f"",
        f"YOLO detections:",
        f"  centers = {len(obs.centers_2d) if obs.centers_2d is not None else 0}/6",
        f"  corners = {len(obs.corners_2d) if obs.corners_2d is not None else 0}/8",
        f"  hough   = {len(hough_segs)}",
        f"",
        f"Solve result:",
    ]
    if sol['rvec'] is not None:
        rvec = sol['rvec'].flatten()
        tvec = sol['tvec'].flatten()
        lines.extend([
            f"  rvec  = ({rvec[0]:+.3f}, {rvec[1]:+.3f}, {rvec[2]:+.3f})",
            f"  tvec  = ({tvec[0]:+.2f}, {tvec[1]:+.2f}, {tvec[2]:+.2f})",
            f"  |t|   = {np.linalg.norm(tvec):.2f}",
            f"  theta1 = {sol['theta1_deg']:+.2f} deg",
            f"  theta2 = {sol['theta2_deg']:+.2f} deg",
            f"  cost  = {sol['cost']:.1f}",
        ])
    else:
        lines.append("  FAILED (returned None)")

    y0 = 30
    dy = 28
    for i, txt in enumerate(lines):
        y = y0 + i * dy
        cv2.putText(vis, txt, (15, y), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (60, 60, 60), 3)
        cv2.putText(vis, txt, (15, y), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (200, 200, 200), 1)
    return vis


def make_grid(panels):
    H, W = panels[0].shape[:2]
    grid = np.zeros((2 * H, 2 * W, 3), dtype=np.uint8)
    grid[:H, :W] = panels[0]
    grid[:H, W:] = panels[1]
    grid[H:, :W] = panels[2]
    grid[H:, W:] = panels[3]
    cv2.line(grid, (W, 0), (W, 2 * H), (255, 255, 255), 2)
    cv2.line(grid, (0, H), (2 * W, H), (255, 255, 255), 2)
    return grid


def run_pipeline():
    detector = YOLODetector(str(KP_MODEL), conf_threshold=0.25, device="mps")
    segmenter = YOLOCubeSegmenter(str(SEG_MODEL), conf_threshold=0.25, device="mps")

    frame_paths = sorted(Path(__file__).parent.glob("frame_*.jpg"))
    print(f"Found {len(frame_paths)} frames")

    for img_path in frame_paths:
        img_bgr = cv2.imread(str(img_path))
        if img_bgr is None:
            print(f"Skip {img_path}")
            continue
        img_gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
        frame_id = int(img_path.stem.split('_')[1])

        print(f"\n=== Processing {img_path.name} ===")

        # --- Stage A: YOLO Detection ---
        obs = FrameObservation(frame_id=frame_id, image_bgr=img_bgr, image_gray=img_gray)
        detector.process(obs)
        print(f"  Detector: centers={len(obs.centers_2d) if obs.centers_2d is not None else 0}, "
              f"corners={len(obs.corners_2d) if obs.corners_2d is not None else 0}, "
              f"bbox={obs.cube_bbox}")

        if obs.cube_bbox is None:
            print("  No cube bbox, skip")
            continue

        # --- Stage B: Segmentation ---
        segmenter.process(obs)
        if obs.cube_mask is None:
            print("  No cube mask, skip")
            continue
        print(f"  Segmenter: mask px = {(obs.cube_mask > 0).sum()}")

        # --- Stage E: Edge extraction ---
        refined_mask, hough_segs, hough_buckets, edges = extract_edges(obs)
        print(f"  Edge extraction: hough_segs={len(hough_segs)}")

        # --- Stage C: Pose solving ---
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

        print(f"  Solver: rvec=({sol['rvec'].flatten()}), tvec=({sol['tvec'].flatten()}), "
              f"theta=({sol['theta1_deg']:.2f}, {sol['theta2_deg']:.2f}), cost={sol['cost']:.1f}")

        # --- Visualization ---
        centers_proj, corners_proj, edges_proj, vis_mask = project_model_for_vis(
            sol['rvec'], sol['tvec'], sol['theta1_deg'], sol['theta2_deg'], K
        )

        p1 = draw_observations(img_bgr, obs)
        p2 = draw_solution(img_bgr, centers_proj, corners_proj, edges_proj, vis_mask)
        p3 = draw_mask_panel(img_bgr, obs.cube_mask, refined_mask, obs.cube_bbox)
        p4 = draw_hud(img_bgr, obs, sol, centers_proj, corners_proj, hough_segs)

        # Resize panels for grid (reduce to fit screen)
        scale = 0.5
        panels = [cv2.resize(p, None, fx=scale, fy=scale) for p in (p1, p2, p3, p4)]
        grid = make_grid(panels)

        out_path = OUT_DIR / f"e2e_{frame_id:03d}.jpg"
        cv2.imwrite(str(out_path), grid, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
        print(f"  -> {out_path}")


if __name__ == "__main__":
    run_pipeline()
