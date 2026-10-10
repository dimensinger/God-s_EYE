"""测试 cube_mask 的"保颜色 / 保方差"膨胀, 评估能否更紧贴魔方真实边缘。

动机:
- YOLO-seg 给出的 cube_mask 偶尔会比真实魔方略小, 边缘的真角点
  会被排除在外, 因此**不能内腐蚀**。
- 简单 cv2.dilate 会把手指吸进来。需要 conditional dilate:
  仅当 ring 内的像素**长得像魔方**才并入。
- 两种判据:
    (1) 保方差: 局部 BGR 三通道方差和 > 阈值
        —— 魔方贴片间黑缝 + 多色拼接 → 高方差; 手指肌肤平滑 → 低方差
    (2) 保颜色: ring 像素到 cube_mask 内 LAB 像素集合的最近距离 < 阈值
        —— 手指肉色与魔方贴片色在 LAB 空间分得开

本脚本只测试这两种膨胀, 输出 5 张 batch/015 样张可视化, 不动主管线。

运行:
    conda activate cube_visualization
    python test/module_c_pose/development/solver_lab/test_mask_grow.py
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Tuple

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(PROJECT_ROOT))

from core.pipeline.observation import FrameObservation
from test.module_a_detection.history.detector_yolo import YOLODetector
from core.module_b_segmentation.segmenter_hand import YOLOCubeSegmenter

try:
    from scipy.spatial import cKDTree
    HAS_SCIPY = True
except ImportError:
    HAS_SCIPY = False


# --- 路径 ---
BATCH_DIR = Path(
    "/Users/tcy/Documents/God_s_EyE/Rubiks_RealDatalabel_Pipeline/02_workspace/batch/015"
)
KP_MODEL = PROJECT_ROOT / "models/keypoint_detection/keydetection.pt"
SEG_MODEL = PROJECT_ROOT / "models/segmentation/seg_best.pt"
OUT_DIR = Path(__file__).resolve().parent

SAMPLE_INDICES = [0, 50, 100, 150, 175]

# --- 膨胀超参 ---
RING_RADIUS = 14               # 候选膨胀环宽度 (px), 决定最大允许扩张量
VAR_KSIZE = 9                  # 局部方差窗口
VAR_THRESH = 250.0             # BGR 三通道方差总和阈值 (经验初值)
COLOR_KSIZE = 5                # LAB 平滑窗口 (抑制单像素噪点)
COLOR_DIST_THRESH = 18.0       # LAB 最近邻距离阈值
INNER_SAMPLE_LIMIT = 3000      # 内部颜色采样上限 (用于最近邻查询)


# ============================================================
#  局部方差 (BGR 三通道求和)
# ============================================================

def local_variance(image_bgr: np.ndarray, ksize: int = VAR_KSIZE) -> np.ndarray:
    img = image_bgr.astype(np.float32)
    total = np.zeros(img.shape[:2], dtype=np.float32)
    for c in range(3):
        ch = img[:, :, c]
        mean = cv2.boxFilter(ch, ddepth=-1, ksize=(ksize, ksize))
        mean_sq = cv2.boxFilter(ch ** 2, ddepth=-1, ksize=(ksize, ksize))
        total += np.maximum(mean_sq - mean ** 2, 0.0)
    return total


# ============================================================
#  膨胀候选 ring
# ============================================================

def compute_ring(cube_mask: np.ndarray, radius: int = RING_RADIUS) -> np.ndarray:
    kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE, (2 * radius + 1, 2 * radius + 1)
    )
    dilated = cv2.dilate(cube_mask, kernel)
    ring = ((dilated > 0) & (cube_mask == 0)).astype(np.uint8) * 255
    return ring


# ============================================================
#  方差膨胀
# ============================================================

def variance_grow(
    image_bgr: np.ndarray, cube_mask: np.ndarray
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    var_map = local_variance(image_bgr)
    ring = compute_ring(cube_mask)
    growable = (ring > 0) & (var_map > VAR_THRESH)
    out = cube_mask.copy()
    out[growable] = 255
    return out, ring, var_map


# ============================================================
#  颜色膨胀 (LAB 最近邻距离)
# ============================================================

def color_grow(
    image_bgr: np.ndarray, cube_mask: np.ndarray
) -> Tuple[np.ndarray, np.ndarray]:
    img_lab = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    img_lab_smooth = cv2.boxFilter(img_lab, ddepth=-1, ksize=(COLOR_KSIZE, COLOR_KSIZE))

    inner_ys, inner_xs = np.where(cube_mask > 0)
    if len(inner_ys) == 0:
        return cube_mask.copy(), np.zeros_like(cube_mask)

    n_inner = len(inner_ys)
    n_sample = min(INNER_SAMPLE_LIMIT, n_inner)
    rng = np.random.default_rng(seed=42)
    pick = rng.choice(n_inner, n_sample, replace=False)
    inner_samples = img_lab_smooth[inner_ys[pick], inner_xs[pick]]  # (N, 3)

    ring = compute_ring(cube_mask)
    ring_ys, ring_xs = np.where(ring > 0)
    if len(ring_ys) == 0:
        return cube_mask.copy(), ring

    ring_pixels = img_lab_smooth[ring_ys, ring_xs]  # (M, 3)

    if HAS_SCIPY:
        tree = cKDTree(inner_samples)
        min_dists, _ = tree.query(ring_pixels, k=1)
    else:
        # numpy fallback (chunked)
        chunk = 1500
        min_dists = np.empty(len(ring_pixels), dtype=np.float32)
        for i in range(0, len(ring_pixels), chunk):
            rp = ring_pixels[i:i+chunk]
            d = np.linalg.norm(rp[:, None, :] - inner_samples[None, :, :], axis=-1)
            min_dists[i:i+chunk] = d.min(axis=1)

    keep = min_dists < COLOR_DIST_THRESH
    out = cube_mask.copy()
    out[ring_ys[keep], ring_xs[keep]] = 255
    return out, ring


# ============================================================
#  可视化
# ============================================================

def _hud(img: np.ndarray, lines):
    for i, line in enumerate(lines):
        y = 28 + i * 24
        cv2.putText(img, line, (12, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 3)
        cv2.putText(img, line, (12, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)


def panel_original(img_bgr, cube_mask, cube_bbox, blur_val):
    vis = img_bgr.copy()
    overlay = vis.copy()
    overlay[cube_mask > 0] = (80, 200, 80)
    vis = cv2.addWeighted(overlay, 0.32, vis, 0.68, 0)
    contours, _ = cv2.findContours(cube_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(vis, contours, -1, (0, 255, 0), 2)
    if cube_bbox is not None:
        x, y, w, h = cube_bbox
        cv2.rectangle(vis, (x, y), (x + w, y + h), (0, 255, 255), 2)
    _hud(vis, [
        "panel A / original cube_mask",
        f"orig mask px = {int((cube_mask > 0).sum())}",
        f"blur(VarLap) = {blur_val:.1f}",
    ])
    return vis


def panel_var_heat(img_bgr, var_map, ring):
    vmax = float(np.percentile(var_map, 99.5))
    vmax = max(vmax, 1.0)
    var_norm = np.clip(var_map / vmax * 255, 0, 255).astype(np.uint8)
    heat = cv2.applyColorMap(var_norm, cv2.COLORMAP_INFERNO)
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    base = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    base = (base * 0.4).astype(np.uint8)
    vis = cv2.addWeighted(base, 0.35, heat, 0.65, 0)
    # ring 边界
    contours, _ = cv2.findContours(ring, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(vis, contours, -1, (0, 255, 255), 1)
    _hud(vis, [
        "panel B / local variance heatmap",
        f"BGR var sum, p99.5 = {vmax:.0f}",
        f"thresh = {VAR_THRESH:.0f}",
        "yellow contour = grow ring",
    ])
    return vis


def panel_grown(img_bgr, original_mask, grown_mask, label, new_color, extra_lines=None):
    base = (img_bgr * 0.55).astype(np.uint8)
    overlay = base.copy()
    overlay[original_mask > 0] = (60, 180, 60)
    base = cv2.addWeighted(overlay, 0.45, base, 0.55, 0)
    new_pixels = (grown_mask > 0) & (original_mask == 0)
    overlay = base.copy()
    overlay[new_pixels] = new_color
    base = cv2.addWeighted(overlay, 0.65, base, 0.35, 0)
    # 膨胀后整体轮廓
    contours, _ = cv2.findContours(grown_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(base, contours, -1, (255, 255, 255), 1)
    n_new = int(new_pixels.sum())
    n_orig = int((original_mask > 0).sum())
    pct = (n_new / max(n_orig, 1)) * 100
    lines = [
        f"panel / {label}",
        f"green = original mask",
        f"colored = newly grown px",
        f"new = {n_new} (+{pct:.1f}% of orig)",
    ]
    if extra_lines:
        lines.extend(extra_lines)
    _hud(base, lines)
    return base


def make_panel_grid(panels):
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

def main() -> None:
    imgs = sorted(BATCH_DIR.glob("*.jpg"))
    if not imgs:
        raise FileNotFoundError(f"未在 {BATCH_DIR} 找到 .jpg 文件")

    detector = YOLODetector(str(KP_MODEL), conf_threshold=0.25)
    segmenter = YOLOCubeSegmenter(str(SEG_MODEL), conf_threshold=0.25)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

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

        if obs.cube_mask is None:
            print(f"[{idx:03d}] no cube_mask, skip")
            continue

        roi = obs.cube_mask > 0
        if roi.sum() > 100:
            lap = cv2.Laplacian(img_gray, cv2.CV_64F)
            blur_val = float(lap[roi].var())
        else:
            blur_val = float("nan")

        grown_var, ring_var, var_map = variance_grow(img_bgr, obs.cube_mask)
        grown_col, _ring_col = color_grow(img_bgr, obs.cube_mask)

        # YOLO corner 是否被原 mask 覆盖? 这一指标证明 "mask 偏小, 需要外扩"
        if obs.corners_2d is not None and len(obs.corners_2d) > 0:
            ys = obs.corners_2d[:, 1].astype(int).clip(0, obs.cube_mask.shape[0] - 1)
            xs = obs.corners_2d[:, 0].astype(int).clip(0, obs.cube_mask.shape[1] - 1)
            in_orig = int((obs.cube_mask[ys, xs] > 0).sum())
            in_var = int((grown_var[ys, xs] > 0).sum())
            in_col = int((grown_col[ys, xs] > 0).sum())
            n_corners = len(obs.corners_2d)
        else:
            in_orig = in_var = in_col = n_corners = 0

        p1 = panel_original(img_bgr, obs.cube_mask, obs.cube_bbox, blur_val)
        p2 = panel_var_heat(img_bgr, var_map, ring_var)
        p3 = panel_grown(
            img_bgr, obs.cube_mask, grown_var,
            "variance grow (BGR var > thresh)",
            (180, 80, 255),
            extra_lines=[f"corners inside: {in_var}/{n_corners}"],
        )
        p4 = panel_grown(
            img_bgr, obs.cube_mask, grown_col,
            "color grow (LAB NN dist < thresh)",
            (0, 165, 255),
            extra_lines=[f"corners inside: {in_col}/{n_corners}"],
        )

        scale = 0.5
        panels = [cv2.resize(p, None, fx=scale, fy=scale) for p in (p1, p2, p3, p4)]
        grid = make_panel_grid(panels)
        out_path = OUT_DIR / f"grow_{idx:03d}_{img_path.stem[-12:]}.jpg"
        cv2.imwrite(str(out_path), grid, [int(cv2.IMWRITE_JPEG_QUALITY), 88])

        n_orig = int(roi.sum())
        n_var_new = int(((grown_var > 0) & ~roi).sum())
        n_col_new = int(((grown_col > 0) & ~roi).sum())
        print(f"\n[{idx:03d}] {img_path.name}")
        print(f"  blur(VarLap)   = {blur_val:.1f}")
        print(f"  orig mask px   = {n_orig:>7d}")
        print(f"  var-grow new   = {n_var_new:>7d}  (+{n_var_new/max(n_orig,1)*100:.1f}%)")
        print(f"  color-grow new = {n_col_new:>7d}  (+{n_col_new/max(n_orig,1)*100:.1f}%)")
        print(f"  corners inside  orig/var/color = {in_orig}/{in_var}/{in_col}  of {n_corners}")
        print(f"  saved -> {out_path}")


if __name__ == "__main__":
    main()
