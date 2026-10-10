"""Sanity check: 在 A+B 输出的基础上探索 CV 角点精化方案 (不修改 Module C)。

针对的方案 (讨论稿):
    1. cube_mask 限定 ROI → Canny → 形态学闭合 → HoughLinesP 抽线段
    2. 按角度聚类成 ≤3 个主方向 (3 个可见面各贡献一组平行线)
    3. 不同方向的线段两两求交点 → 候选角点池
    4. YOLO corner 在 15 px 半径内吸附到最近候选交点
    5. 如果 corner 凸包近似四边形 → 单应映射 → 反投影 4×4 网格,
       看预测位置是否能命中候选交点 (评估"补点"杠杆)
    6. 运动模糊门控: cube_mask ROI 的 VarLaplacian < 50 视作模糊

本脚本**只读**: 复用 A+B 的副作用, 不写入 obs.refined_corners,
不动 Module C / interfaces / pipeline。

输出:
    每帧一张 4 宫格大图 (panel grid),保存到本目录。
    - 左上: 原图 + cube_mask + YOLO 角点
    - 右上: Canny 边缘 + HoughLinesP 线段 (按方向聚类着色)
    - 左下: 候选交点 (满足两组方向相交,落在 cube_mask 内)
    - 右下: YOLO → 吸附箭头 + 单应预测的 4×4 网格

运行:
    conda activate cube_visualization
    python test/module_c_pose/development/solver_lab/test_keypoint_refine.py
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


# --- 路径配置 ---
BATCH_DIR = Path(
    "/Users/tcy/Documents/God_s_EyE/Rubiks_RealDatalabel_Pipeline/02_workspace/batch/015"
)
KP_MODEL = PROJECT_ROOT / "models/keypoint_detection/keydetection.pt"
SEG_MODEL = PROJECT_ROOT / "models/segmentation/seg_best.pt"
OUT_DIR = Path(__file__).resolve().parent

# 5 个采样帧 (覆盖不同遮挡 / 运动状态)
SAMPLE_INDICES = [0, 50, 100, 150, 175]

# --- 算法超参 (sanity check 用, 不是最终调优) ---
CANNY_LO = 50
CANNY_HI = 150
MORPH_KSIZE = 3
HOUGH_THRESH = 30
HOUGH_MIN_LEN = 25
HOUGH_MAX_GAP = 8
N_DIR_CLUSTERS = 3            # 最多 3 组主方向
ANGLE_BINS = 36                # 5° 一格
SNAP_MAX_DIST = 15.0
GRID_HIT_DIST = 10.0
BLUR_THRESHOLD = 50.0          # VarLaplacian 阈值


# ============================================================
#  阶段 1: 边缘 / 线段抽取
# ============================================================

def extract_edges(image_gray: np.ndarray, cube_mask: np.ndarray) -> np.ndarray:
    """Canny + 形态学闭合, 只在 cube_mask 内有效。"""
    masked = image_gray.copy()
    masked[cube_mask == 0] = 0
    edges = cv2.Canny(masked, CANNY_LO, CANNY_HI, apertureSize=3)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (MORPH_KSIZE, MORPH_KSIZE))
    edges = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel)
    # 再次裁到 cube_mask 内, 避免膨胀外溢
    edges = cv2.bitwise_and(edges, edges, mask=cube_mask)
    return edges


def hough_lines(edges: np.ndarray) -> np.ndarray:
    """HoughLinesP → (N, 4) x1,y1,x2,y2。"""
    lines = cv2.HoughLinesP(
        edges,
        rho=1,
        theta=np.pi / 180,
        threshold=HOUGH_THRESH,
        minLineLength=HOUGH_MIN_LEN,
        maxLineGap=HOUGH_MAX_GAP,
    )
    if lines is None:
        return np.empty((0, 4), dtype=np.float32)
    return lines[:, 0].astype(np.float32)


# ============================================================
#  阶段 2: 方向聚类
# ============================================================

def cluster_by_direction(
    lines: np.ndarray, n_clusters: int = N_DIR_CLUSTERS, bin_count: int = ANGLE_BINS
) -> Tuple[np.ndarray, np.ndarray]:
    """把线段按角度 (mod π) 聚类。

    Returns:
        cluster_id: (N,) int, 每条线属于哪个方向簇 (-1 表无效)
        peak_angles: (K,) float, 每个簇的代表角度 (rad, in [0, π))
    """
    if len(lines) == 0:
        return np.empty(0, dtype=int), np.empty(0, dtype=np.float32)

    dx = lines[:, 2] - lines[:, 0]
    dy = lines[:, 3] - lines[:, 1]
    lengths = np.hypot(dx, dy)
    angles = np.arctan2(dy, dx) % np.pi  # [0, π)

    # 以线长加权的角度直方图
    hist, edges = np.histogram(
        angles, bins=bin_count, range=(0.0, np.pi), weights=lengths
    )

    # 寻峰: 最少分隔 20° (≈ 4 bins @ 5°/bin), 圆环距离
    peak_bins: List[int] = []
    min_sep = max(1, bin_count // 9)
    for idx in np.argsort(hist)[::-1]:
        if hist[idx] <= 0:
            continue
        if len(peak_bins) >= n_clusters:
            break
        if all(
            min(abs(idx - p), bin_count - abs(idx - p)) >= min_sep
            for p in peak_bins
        ):
            peak_bins.append(int(idx))

    bin_w = np.pi / bin_count
    peak_angles = np.array([b * bin_w + bin_w / 2 for b in peak_bins], dtype=np.float32)

    if len(peak_angles) == 0:
        return -np.ones(len(lines), dtype=int), peak_angles

    # 把每条线分配到最接近的 peak (圆环角度差)
    diffs = angles[:, None] - peak_angles[None, :]
    diffs = (diffs + np.pi / 2) % np.pi - np.pi / 2  # [-π/2, π/2]
    cluster_id = np.argmin(np.abs(diffs), axis=1)
    return cluster_id, peak_angles


# ============================================================
#  阶段 3: 候选交点
# ============================================================

def line_intersection(l1: np.ndarray, l2: np.ndarray) -> Optional[Tuple[float, float]]:
    """两条线段视作无穷直线求交。返回 None 表示平行。"""
    x1, y1, x2, y2 = l1
    x3, y3, x4, y4 = l2
    denom = (x1 - x2) * (y3 - y4) - (y1 - y2) * (x3 - x4)
    if abs(denom) < 1e-6:
        return None
    t = ((x1 - x3) * (y3 - y4) - (y1 - y3) * (x3 - x4)) / denom
    return float(x1 + t * (x2 - x1)), float(y1 + t * (y2 - y1))


def compute_candidates(
    lines: np.ndarray, cluster_id: np.ndarray, cube_mask: np.ndarray
) -> np.ndarray:
    """不同方向簇之间两两求交, 落在 cube_mask 内才保留。"""
    H, W = cube_mask.shape
    out: List[Tuple[float, float]] = []
    n = len(lines)
    for i in range(n):
        if cluster_id[i] < 0:
            continue
        for j in range(i + 1, n):
            if cluster_id[j] < 0 or cluster_id[i] == cluster_id[j]:
                continue
            p = line_intersection(lines[i], lines[j])
            if p is None:
                continue
            x, y = int(round(p[0])), int(round(p[1]))
            if 0 <= x < W and 0 <= y < H and cube_mask[y, x] > 0:
                out.append(p)
    if not out:
        return np.empty((0, 2), dtype=np.float32)
    return np.array(out, dtype=np.float32)


# ============================================================
#  阶段 4: YOLO corner 吸附
# ============================================================

def snap_corners(
    yolo_corners: np.ndarray, candidates: np.ndarray, max_dist: float = SNAP_MAX_DIST
) -> Tuple[np.ndarray, np.ndarray]:
    """每个 YOLO corner 找最近候选, 距离 ≤ max_dist 才吸附。

    Returns:
        snapped: (M, 2) 吸附后坐标 (未吸附则保持原值)
        snap_mask: (M,) bool, True 表示吸附成功
    """
    M = len(yolo_corners)
    if M == 0:
        return np.empty((0, 2), dtype=np.float32), np.empty(0, dtype=bool)
    snapped = yolo_corners.copy().astype(np.float32)
    snap_mask = np.zeros(M, dtype=bool)
    if len(candidates) == 0:
        return snapped, snap_mask
    for i, (cx, cy) in enumerate(yolo_corners):
        d = np.hypot(candidates[:, 0] - cx, candidates[:, 1] - cy)
        j = int(np.argmin(d))
        if d[j] <= max_dist:
            snapped[i] = candidates[j]
            snap_mask[i] = True
    return snapped, snap_mask


# ============================================================
#  阶段 5: 单应反投影 4×4 网格 (补点可行性评估)
# ============================================================

def extract_face_quad(corners_2d: np.ndarray) -> Optional[np.ndarray]:
    """corners 的凸包是否近似四边形? 若是返回 TL,TR,BR,BL 顺序的四点。"""
    if corners_2d is None or len(corners_2d) < 4:
        return None
    pts = corners_2d.astype(np.float32)
    hull = cv2.convexHull(pts)
    if len(hull) < 4:
        return None
    epsilon = 0.05 * cv2.arcLength(hull, True)
    approx = cv2.approxPolyDP(hull, epsilon, True).reshape(-1, 2)
    if len(approx) != 4:
        return None
    # 顺时针排成 TL, TR, BR, BL
    s = approx.sum(axis=1)
    diff = np.diff(approx, axis=1).flatten()
    tl = approx[np.argmin(s)]
    br = approx[np.argmax(s)]
    tr = approx[np.argmin(diff)]
    bl = approx[np.argmax(diff)]
    return np.array([tl, tr, br, bl], dtype=np.float32)


def project_grid(face_quad: np.ndarray, grid_n: int = 4) -> np.ndarray:
    """从单位正方形 → 4 个面外角的单应, 反投影 grid_n × grid_n 网格。"""
    src = np.array([[0, 0], [1, 0], [1, 1], [0, 1]], dtype=np.float32)
    H = cv2.getPerspectiveTransform(src, face_quad)
    u, v = np.meshgrid(
        np.linspace(0, 1, grid_n), np.linspace(0, 1, grid_n), indexing="xy"
    )
    pts = np.stack([u.flatten(), v.flatten()], axis=1).reshape(-1, 1, 2).astype(np.float32)
    proj = cv2.perspectiveTransform(pts, H).reshape(-1, 2)
    return proj


def measure_grid_hits(
    predicted: np.ndarray, candidates: np.ndarray, max_dist: float = GRID_HIT_DIST
) -> np.ndarray:
    """每个预测网格点是否能命中候选交点 (max_dist 半径内)。"""
    n = len(predicted)
    if n == 0 or len(candidates) == 0:
        return np.zeros(n, dtype=bool)
    hits = np.zeros(n, dtype=bool)
    for i, p in enumerate(predicted):
        d = np.hypot(candidates[:, 0] - p[0], candidates[:, 1] - p[1])
        if d.min() <= max_dist:
            hits[i] = True
    return hits


# ============================================================
#  阶段 6: 运动模糊度量
# ============================================================

def blur_metric(image_gray: np.ndarray, cube_mask: np.ndarray) -> float:
    if cube_mask is None:
        return float("nan")
    if int((cube_mask > 0).sum()) < 100:
        return float("nan")
    lap = cv2.Laplacian(image_gray, cv2.CV_64F)
    return float(lap[cube_mask > 0].var())


# ============================================================
#  可视化
# ============================================================

CLUSTER_COLORS = [
    (0, 200, 255),   # 橙
    (180, 255, 0),   # 青绿
    (255, 100, 200), # 粉
]


def panel_input(img: np.ndarray, obs: FrameObservation, blur: float) -> np.ndarray:
    """左上: 原图 + cube_mask 半透明 + YOLO 角点。"""
    vis = img.copy()
    if obs.cube_mask is not None:
        overlay = vis.copy()
        overlay[obs.cube_mask > 0] = (80, 200, 80)
        vis = cv2.addWeighted(overlay, 0.30, vis, 0.70, 0)
    if obs.cube_bbox is not None:
        x, y, w, h = obs.cube_bbox
        cv2.rectangle(vis, (x, y), (x + w, y + h), (0, 255, 255), 2)
    if obs.corners_2d is not None:
        for cx, cy in obs.corners_2d:
            cv2.circle(vis, (int(cx), int(cy)), 6, (0, 0, 255), -1)
            cv2.circle(vis, (int(cx), int(cy)), 7, (255, 255, 255), 1)
    if obs.centers_2d is not None:
        for cx, cy in obs.centers_2d:
            cv2.circle(vis, (int(cx), int(cy)), 7, (255, 0, 255), -1)
    is_blur = "BLURRY" if (blur == blur and blur < BLUR_THRESHOLD) else "sharp"
    _put_hud(vis, [
        "panel 1 / input (A+B)",
        f"blur(VarLap)={blur:.1f} [{is_blur}]",
        f"YOLO corners={0 if obs.corners_2d is None else len(obs.corners_2d)}/8",
        f"YOLO centers={0 if obs.centers_2d is None else len(obs.centers_2d)}/6",
    ])
    return vis


def panel_edges(
    img: np.ndarray,
    edges: np.ndarray,
    lines: np.ndarray,
    cluster_id: np.ndarray,
    peak_angles: np.ndarray,
) -> np.ndarray:
    """右上: 灰度底图 + 边缘 + 按方向着色的线段。"""
    base = cv2.cvtColor(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR)
    base = (base * 0.5).astype(np.uint8)
    # 边缘高亮
    base[edges > 0] = (200, 200, 200)
    # 线段
    for i, (x1, y1, x2, y2) in enumerate(lines):
        c = cluster_id[i]
        col = CLUSTER_COLORS[c] if 0 <= c < len(CLUSTER_COLORS) else (128, 128, 128)
        cv2.line(base, (int(x1), int(y1)), (int(x2), int(y2)), col, 2)
    angle_str = ",".join(f"{np.degrees(a):.0f}°" for a in peak_angles)
    _put_hud(base, [
        "panel 2 / Canny + HoughLinesP",
        f"lines={len(lines)}",
        f"peaks=[{angle_str}]",
    ])
    return base


def panel_candidates(img: np.ndarray, candidates: np.ndarray) -> np.ndarray:
    """左下: 灰底 + 候选交点。"""
    base = cv2.cvtColor(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR)
    base = (base * 0.4).astype(np.uint8)
    for x, y in candidates:
        cv2.circle(base, (int(x), int(y)), 3, (255, 255, 255), -1)
        cv2.circle(base, (int(x), int(y)), 4, (0, 165, 255), 1)
    _put_hud(base, [
        "panel 3 / candidate intersections",
        f"#candidates={len(candidates)}",
        f"(filter: two-dir + inside cube_mask)",
    ])
    return base


def panel_snap(
    img: np.ndarray,
    obs: FrameObservation,
    candidates: np.ndarray,
    snapped: np.ndarray,
    snap_mask: np.ndarray,
    face_quad: Optional[np.ndarray],
    predicted_grid: Optional[np.ndarray],
    grid_hits: Optional[np.ndarray],
) -> np.ndarray:
    """右下: 吸附箭头 + 单应预测网格。"""
    vis = img.copy()
    # 暗化背景
    vis = (vis * 0.45).astype(np.uint8)
    # 候选点淡色
    for x, y in candidates:
        cv2.circle(vis, (int(x), int(y)), 2, (90, 90, 90), -1)
    # 面四边形
    if face_quad is not None:
        cv2.polylines(vis, [face_quad.astype(int).reshape(-1, 1, 2)], True, (255, 255, 0), 2)
    # 预测网格
    n_hit = 0
    n_grid = 0
    if predicted_grid is not None and grid_hits is not None:
        n_grid = len(predicted_grid)
        for i, (x, y) in enumerate(predicted_grid):
            if grid_hits[i]:
                col = (0, 255, 0)
                r = 9
                n_hit += 1
            else:
                col = (60, 60, 200)
                r = 6
            cv2.drawMarker(vis, (int(x), int(y)), col, cv2.MARKER_CROSS, r * 2, 2)
    # 吸附箭头 (YOLO原始 → snapped)
    n_snap = 0
    if obs.corners_2d is not None:
        for i, (x0, y0) in enumerate(obs.corners_2d):
            x1, y1 = snapped[i]
            color_old = (60, 60, 200)
            cv2.circle(vis, (int(x0), int(y0)), 5, color_old, 2)
            if snap_mask[i]:
                n_snap += 1
                cv2.arrowedLine(
                    vis, (int(x0), int(y0)), (int(x1), int(y1)),
                    (0, 255, 255), 2, tipLength=0.4
                )
                cv2.circle(vis, (int(x1), int(y1)), 5, (0, 255, 255), -1)
    _put_hud(vis, [
        "panel 4 / snap + grid prediction",
        f"snap hits={n_snap}/{0 if obs.corners_2d is None else len(obs.corners_2d)} (R<={SNAP_MAX_DIST:.0f}px)",
        f"face quad={'yes' if face_quad is not None else 'no'}",
        f"grid hits={n_hit}/{n_grid}" if n_grid else "grid: N/A",
    ])
    return vis


def _put_hud(img: np.ndarray, lines: List[str]) -> None:
    for i, line in enumerate(lines):
        y = 28 + i * 24
        cv2.putText(img, line, (12, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 3)
        cv2.putText(img, line, (12, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)


def make_grid_image(panels: List[np.ndarray]) -> np.ndarray:
    """2×2 拼接。所有 panel 假设 shape 相同。"""
    H, W = panels[0].shape[:2]
    grid = np.zeros((2 * H, 2 * W, 3), dtype=np.uint8)
    grid[:H, :W] = panels[0]
    grid[:H, W:] = panels[1]
    grid[H:, :W] = panels[2]
    grid[H:, W:] = panels[3]
    # 分隔线
    cv2.line(grid, (W, 0), (W, 2 * H), (255, 255, 255), 2)
    cv2.line(grid, (0, H), (2 * W, H), (255, 255, 255), 2)
    return grid


# ============================================================
#  主流程
# ============================================================

def main() -> None:
    imgs = sorted(BATCH_DIR.glob("*.jpg"))
    if not imgs:
        raise FileNotFoundError(f"未在 {BATCH_DIR} 找到 .jpg 文件")

    detector = YOLODetector(str(KP_MODEL), conf_threshold=0.25)
    segmenter = YOLOCubeSegmenter(str(SEG_MODEL), conf_threshold=0.25)

    OUT_DIR.mkdir(parents=True, exist_ok=True)

    for idx in SAMPLE_INDICES:
        if idx >= len(imgs):
            print(f"[跳过] idx={idx} 超出可用图片数")
            continue
        img_path = imgs[idx]
        img_bgr = cv2.imread(str(img_path))
        if img_bgr is None:
            print(f"[跳过] 无法读取 {img_path}")
            continue
        img_gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)

        obs = FrameObservation(frame_id=idx, image_bgr=img_bgr, image_gray=img_gray)
        detector.process(obs)
        segmenter.process(obs)

        if obs.cube_mask is None:
            print(f"[{idx:03d}] cube_mask 为空, 跳过 CV 精化分析")
            continue

        blur = blur_metric(img_gray, obs.cube_mask)
        edges = extract_edges(img_gray, obs.cube_mask)
        lines = hough_lines(edges)
        cluster_id, peak_angles = cluster_by_direction(lines)
        candidates = compute_candidates(lines, cluster_id, obs.cube_mask)
        snapped, snap_mask = snap_corners(
            np.empty((0, 2)) if obs.corners_2d is None else obs.corners_2d,
            candidates,
        )

        # 单应反投影 (用 YOLO 原始 corner 的凸包)
        face_quad = extract_face_quad(obs.corners_2d)
        predicted_grid = None
        grid_hits = None
        if face_quad is not None:
            predicted_grid = project_grid(face_quad, grid_n=4)
            grid_hits = measure_grid_hits(predicted_grid, candidates)

        # 控制台日志
        print(f"\n[{idx:03d}] {img_path.name}")
        print(f"  blur(VarLap)  = {blur:.1f}  ({'BLURRY' if blur < BLUR_THRESHOLD else 'sharp'})")
        print(f"  yolo corners  = {0 if obs.corners_2d is None else len(obs.corners_2d)}")
        print(f"  hough lines   = {len(lines)}")
        print(f"  peak angles   = {[round(np.degrees(a),1) for a in peak_angles]}")
        print(f"  candidates    = {len(candidates)}")
        print(f"  snap hits     = {int(snap_mask.sum())}")
        if face_quad is not None:
            print(f"  grid hits     = {int(grid_hits.sum())}/16")

        # 四宫格可视化
        p1 = panel_input(img_bgr, obs, blur)
        p2 = panel_edges(img_bgr, edges, lines, cluster_id, peak_angles)
        p3 = panel_candidates(img_bgr, candidates)
        p4 = panel_snap(
            img_bgr, obs, candidates, snapped, snap_mask,
            face_quad, predicted_grid, grid_hits
        )

        # 缩到一半,降低输出文件体积
        scale = 0.5
        panels_small = [
            cv2.resize(p, (0, 0), fx=scale, fy=scale) for p in (p1, p2, p3, p4)
        ]
        grid = make_grid_image(panels_small)
        out_path = OUT_DIR / f"frame_{idx:03d}_{img_path.stem[-12:]}.jpg"
        cv2.imwrite(str(out_path), grid, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
        print(f"  saved -> {out_path}")


if __name__ == "__main__":
    main()
