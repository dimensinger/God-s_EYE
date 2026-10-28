"""在 refine_cube_mask 精修后, 用三条约束重测 Canny+HoughLines+intersection 抽取效果。

相比旧版 `test_keypoint_refine.py`, 关键改动:
    1. **Canny 只在精修后的 cube_mask 内做** (mask 外灰度置 0) → 避免吸到手指轮廓的假边
    2. **minLineLength = bbox_w / 8** (动态), 用 bbox 短边长度挂钩, 跟魔方尺寸自适应
    3. **6 个方向聚类** (每 30° 一桶), 容忍旋转层带来的额外方向
    4. **交点距离两条线段端点都必须 < TAU**, 不允许"远端无限延伸的虚假交点"
    5. **不再做凸包单应预测**, 单帧角点拟单面的路线已经放弃

样张: batch/015 frame [0, 50, 100, 150, 175]
输出: edge_v2_<idx>_*.jpg 4-panel grid 到本目录

运行:
    conda activate cube_visualization
    python test/module_c_pose/development/solver_lab/test_edge_lines_v2.py
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import List, Optional, Tuple

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(PROJECT_ROOT))

from core.pipeline.observation import FrameObservation
from test.module_a_detection.history.detector_yolo import YOLODetector
from core.module_b_segmentation.segmenter_hand import YOLOCubeSegmenter
from core.shared import refine_cube_mask


BATCH_DIR = Path(
    "/Users/tcy/Documents/God_s_EyE/Rubiks_RealDatalabel_Pipeline/02_workspace/batch/015"
)
KP_MODEL = PROJECT_ROOT / "models/keypoint_detection/keydetection.pt"
SEG_MODEL = PROJECT_ROOT / "models/segmentation/seg_best.pt"
OUT_DIR = Path(__file__).resolve().parent

SAMPLE_INDICES = [0, 50, 100, 150, 175]

# --- 参数 ---
# 2026-05-12 v2.1: 上一轮 HOUGH_THRESH=40 太严, 只抓到外轮廓, 内部贴片线被滤掉
#   → 下调 HOUGH_THRESH (40→25), 放宽 max gap (8→12), 同步把 Canny 低阈下移 (60→40)
#   多余的线由 6 方向桶 + TAU 端点距离约束兜底过滤
CANNY_LOW = 40
CANNY_HIGH = 140
HOUGH_THRESH = 25
HOUGH_MAX_GAP = 12
MIN_LINE_FRAC = 1.0 / 8   # minLineLength = bbox_short * MIN_LINE_FRAC
N_DIR_BINS = 6            # 30° / bin
INTERSECTION_TAU_PX = 20  # 交点到两条线段任一端点的距离上限
CORNER_HIT_RADIUS = 25    # YOLO 角点判 "被命中" 的半径

# 6 方向配色 (BGR)
DIR_COLORS = [
    (255, 0, 0),     # 0°: blue
    (0, 255, 0),     # 30°: green
    (0, 0, 255),     # 60°: red
    (255, 255, 0),   # 90°: cyan
    (255, 0, 255),   # 120°: magenta
    (0, 255, 255),   # 150°: yellow
]


# ============================================================
#  Canny / Hough
# ============================================================

def canny_within_mask(image_bgr: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """只在 mask 内做 Canny。mask 外灰度置 0, 防止 mask 边界本身产生强假边。

    具体: 先把灰度图掩成 mask 内, 然后侵蚀 mask 一圈 (≈3px) 后再 AND 一次,
    把"原 mask 边沿引入的人工跳变" 过滤掉。
    """
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    masked_gray = np.where(mask > 0, gray, 0).astype(np.uint8)
    edges = cv2.Canny(masked_gray, CANNY_LOW, CANNY_HIGH)
    inner = cv2.erode(mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
    edges[inner == 0] = 0
    return edges


def hough_segments(edges: np.ndarray, min_line_length: int) -> np.ndarray:
    """HoughLinesP。返回 (M, 4) (x1,y1,x2,y2), 不到 min_line_length 不要。"""
    lines = cv2.HoughLinesP(
        edges,
        rho=1,
        theta=np.pi / 180,
        threshold=HOUGH_THRESH,
        minLineLength=min_line_length,
        maxLineGap=HOUGH_MAX_GAP,
    )
    if lines is None:
        return np.empty((0, 4), dtype=np.int32)
    return lines.reshape(-1, 4)


# ============================================================
#  方向聚类 (6 桶)
# ============================================================

def line_angle_rad(seg: np.ndarray) -> float:
    """seg = (x1,y1,x2,y2). 返回 [0, π) 范围内的方向角 (无符号)。"""
    dx = float(seg[2] - seg[0])
    dy = float(seg[3] - seg[1])
    a = np.arctan2(dy, dx)
    if a < 0:
        a += np.pi
    if a >= np.pi:
        a -= np.pi
    return a


def direction_bucket(seg: np.ndarray, n_bins: int = N_DIR_BINS) -> int:
    a = line_angle_rad(seg)
    idx = int(a / (np.pi / n_bins))
    return min(idx, n_bins - 1)


# ============================================================
#  线段几何
# ============================================================

def segment_intersection(s1: np.ndarray, s2: np.ndarray) -> Optional[np.ndarray]:
    """两条无限线 (s1, s2 是线段, 当无限线用) 的交点; 平行 → None。"""
    x1, y1, x2, y2 = map(float, s1)
    x3, y3, x4, y4 = map(float, s2)
    denom = (x1 - x2) * (y3 - y4) - (y1 - y2) * (x3 - x4)
    if abs(denom) < 1e-6:
        return None
    t_num = (x1 - x3) * (y3 - y4) - (y1 - y3) * (x3 - x4)
    px = x1 - t_num / denom * (x1 - x2)
    py = y1 - t_num / denom * (y1 - y2)
    return np.array([px, py], dtype=np.float64)


def point_to_segment_dist(P: np.ndarray, seg: np.ndarray) -> float:
    """点 P 到线段 seg = (x1,y1,x2,y2) 的最短欧氏距离 (端点外按到端点)。"""
    A = np.array([seg[0], seg[1]], dtype=np.float64)
    B = np.array([seg[2], seg[3]], dtype=np.float64)
    AB = B - A
    AP = P - A
    L2 = float(np.dot(AB, AB))
    if L2 < 1e-9:
        return float(np.linalg.norm(P - A))
    t = float(np.dot(AP, AB)) / L2
    t = max(0.0, min(1.0, t))
    closest = A + t * AB
    return float(np.linalg.norm(P - closest))


def find_intersections(
    segs: np.ndarray, buckets: np.ndarray, tau: float
) -> List[Tuple[np.ndarray, int, int]]:
    """两两求交。
    只在**不同方向桶**之间求交; 交点到两条线段距离都必须 < tau。
    返回 [(P, bucket_i, bucket_j), ...]
    """
    out = []
    n = len(segs)
    for i in range(n):
        for j in range(i + 1, n):
            if buckets[i] == buckets[j]:
                continue
            P = segment_intersection(segs[i], segs[j])
            if P is None:
                continue
            if point_to_segment_dist(P, segs[i]) > tau:
                continue
            if point_to_segment_dist(P, segs[j]) > tau:
                continue
            out.append((P, int(buckets[i]), int(buckets[j])))
    return out


# ============================================================
#  可视化
# ============================================================

def _hud(img, lines):
    for i, line in enumerate(lines):
        y = 28 + i * 24
        cv2.putText(img, line, (12, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 3)
        cv2.putText(img, line, (12, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)


def panel_input(img_bgr, refined_mask, cube_bbox, min_line_len):
    vis = img_bgr.copy()
    overlay = vis.copy()
    overlay[refined_mask > 0] = (80, 200, 80)
    vis = cv2.addWeighted(overlay, 0.3, vis, 0.7, 0)
    contours, _ = cv2.findContours(refined_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(vis, contours, -1, (0, 255, 0), 2)
    if cube_bbox is not None:
        x, y, w, h = cube_bbox
        cv2.rectangle(vis, (x, y), (x + w, y + h), (0, 255, 255), 2)
    _hud(vis, [
        "panel A / refined_cube_mask + bbox",
        f"mask px = {int((refined_mask > 0).sum())}",
        f"min_line_len = bbox_w/8 = {min_line_len}px",
    ])
    return vis


def panel_edges(img_bgr, edges, refined_mask):
    base = (img_bgr * 0.45).astype(np.uint8)
    color = base.copy()
    color[edges > 0] = (255, 255, 255)
    contours, _ = cv2.findContours(refined_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(color, contours, -1, (0, 255, 0), 1)
    _hud(color, [
        "panel B / Canny within mask",
        f"thresh = {CANNY_LOW}/{CANNY_HIGH}",
        f"edge px = {int((edges > 0).sum())}",
    ])
    return color


def panel_lines(img_bgr, segs, buckets, refined_mask):
    base = (img_bgr * 0.5).astype(np.uint8)
    contours, _ = cv2.findContours(refined_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(base, contours, -1, (0, 255, 0), 1)
    counts = [0] * N_DIR_BINS
    for seg, b in zip(segs, buckets):
        col = DIR_COLORS[b % N_DIR_BINS]
        cv2.line(base, (int(seg[0]), int(seg[1])), (int(seg[2]), int(seg[3])), col, 2)
        counts[b] += 1
    legend_str = "  ".join([f"{i*30}deg:{counts[i]}" for i in range(N_DIR_BINS)])
    _hud(base, [
        f"panel C / HoughLinesP segments (6-bin direction)",
        f"total = {len(segs)}",
        legend_str,
    ])
    return base


def panel_intersections(img_bgr, refined_mask, segs, buckets, intersections, corners_2d):
    base = (img_bgr * 0.55).astype(np.uint8)
    contours, _ = cv2.findContours(refined_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(base, contours, -1, (0, 255, 0), 1)
    # 灰底淡线
    for seg, b in zip(segs, buckets):
        col = DIR_COLORS[b % N_DIR_BINS]
        col_dim = tuple(int(c * 0.45) for c in col)
        cv2.line(base, (int(seg[0]), int(seg[1])), (int(seg[2]), int(seg[3])), col_dim, 1)
    # 交点
    pts = np.array([p for (p, _, _) in intersections], dtype=np.float32) if intersections else np.empty((0, 2))
    for P, bi, bj in intersections:
        cv2.circle(base, (int(P[0]), int(P[1])), 4, (255, 255, 255), -1)
        cv2.circle(base, (int(P[0]), int(P[1])), 6, (0, 0, 0), 1)
    # YOLO 角点
    hits = 0
    if corners_2d is not None and len(corners_2d) > 0:
        for (cx, cy) in corners_2d.astype(int):
            cv2.circle(base, (cx, cy), CORNER_HIT_RADIUS, (0, 255, 255), 2)
            cv2.circle(base, (cx, cy), 3, (0, 255, 255), -1)
            if len(pts) > 0:
                d = np.linalg.norm(pts - np.array([cx, cy]), axis=1)
                if (d < CORNER_HIT_RADIUS).any():
                    hits += 1
    n_corners = 0 if corners_2d is None else len(corners_2d)
    _hud(base, [
        "panel D / intersections (TAU constraint)",
        f"intersection count = {len(intersections)}",
        f"YOLO corner hit (R={CORNER_HIT_RADIUS}) = {hits}/{n_corners}",
        f"tau={INTERSECTION_TAU_PX}px",
    ])
    return base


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


# ============================================================
#  主流程
# ============================================================

def main():
    imgs = sorted(BATCH_DIR.glob("*.jpg"))
    detector = YOLODetector(str(KP_MODEL), conf_threshold=0.25)
    segmenter = YOLOCubeSegmenter(str(SEG_MODEL), conf_threshold=0.25)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    total_hits = total_corners = 0
    for idx in SAMPLE_INDICES:
        if idx >= len(imgs):
            continue
        img_path = imgs[idx]
        img_bgr = cv2.imread(str(img_path))
        if img_bgr is None:
            continue
        img_gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)

        obs = FrameObservation(frame_id=idx, image_bgr=img_bgr, image_gray=img_gray)
        detector.process(obs)
        segmenter.process(obs)
        if obs.cube_mask is None or obs.cube_bbox is None:
            print(f"[{idx:03d}] missing cube_mask or bbox, skip")
            continue

        refined = refine_cube_mask(img_bgr, obs.cube_mask, obs.cube_bbox)

        bbox_w = int(obs.cube_bbox[2])
        bbox_h = int(obs.cube_bbox[3])
        # 用短边的 1/8 做最小线长, 数学上更稳: 倾斜面的边比较短
        bbox_short = min(bbox_w, bbox_h)
        min_line_len = max(20, int(bbox_short * MIN_LINE_FRAC))

        edges = canny_within_mask(img_bgr, refined)
        segs = hough_segments(edges, min_line_len)
        if len(segs):
            buckets = np.array([direction_bucket(s) for s in segs], dtype=np.int32)
        else:
            buckets = np.array([], dtype=np.int32)
        inters = find_intersections(segs, buckets, INTERSECTION_TAU_PX)

        # YOLO 角点命中
        pts = np.array([p for (p, _, _) in inters], dtype=np.float32) if inters else np.empty((0, 2))
        if obs.corners_2d is not None and len(obs.corners_2d) > 0:
            n_corners = len(obs.corners_2d)
            hits = 0
            for (cx, cy) in obs.corners_2d.astype(int):
                if len(pts) > 0:
                    d = np.linalg.norm(pts - np.array([cx, cy]), axis=1)
                    if (d < CORNER_HIT_RADIUS).any():
                        hits += 1
        else:
            n_corners = hits = 0
        total_hits += hits
        total_corners += n_corners

        p1 = panel_input(img_bgr, refined, obs.cube_bbox, min_line_len)
        p2 = panel_edges(img_bgr, edges, refined)
        p3 = panel_lines(img_bgr, segs, buckets, refined)
        p4 = panel_intersections(img_bgr, refined, segs, buckets, inters, obs.corners_2d)

        scale = 0.5
        panels = [cv2.resize(p, None, fx=scale, fy=scale) for p in (p1, p2, p3, p4)]
        grid = make_grid(panels)
        out_path = OUT_DIR / f"edge_v2_{idx:03d}_{img_path.stem[-12:]}.jpg"
        cv2.imwrite(str(out_path), grid, [int(cv2.IMWRITE_JPEG_QUALITY), 88])

        print(
            f"[{idx:03d}] bbox_short={bbox_short}px  min_line={min_line_len}px  "
            f"segs={len(segs)}  inters={len(inters)}  YOLO_hit={hits}/{n_corners}  "
            f"-> {out_path.name}"
        )

    print("\n=== summary ===")
    print(f"YOLO corner hit: {total_hits}/{total_corners}  ({total_hits / max(total_corners, 1) * 100:.1f}%)")


if __name__ == "__main__":
    main()
