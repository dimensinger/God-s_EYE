"""维纳降噪 + cube_mask 保颜色/保方差膨胀 (v2)。

流程改动 (相比 test_mask_grow.py):
    1. 先用 cube_bbox 圈出魔方区域
    2. 在 bbox 内做维纳滤波 (scipy.signal.wiener, per-channel)
    3. 基于滤波后的图重新计算局部方差 / LAB 颜色判据
    4. RING_RADIUS 14 -> 24, 让膨胀范围更广 (前次仍有 4 个 YOLO 角点
       在膨胀后仍在 mask 外)

输出: grow_w_<idx>_*.jpg 到本目录, 与原版 grow_<idx>_*.jpg 并存对比。

运行:
    conda activate cube_visualization
    python test/module_c_pose/development/solver_lab/test_mask_grow_wiener.py
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Tuple

import cv2
import numpy as np
from scipy.signal import wiener
from scipy.spatial import cKDTree

PROJECT_ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(PROJECT_ROOT))

from core.pipeline.observation import FrameObservation
from test.module_a_detection.history.detector_yolo import YOLODetector
from core.module_b_segmentation.segmenter_hand import YOLOCubeSegmenter


# --- 路径 ---
BATCH_DIR = Path(
    "/Users/tcy/Documents/God_s_EyE/Rubiks_RealDatalabel_Pipeline/02_workspace/batch/015"
)
KP_MODEL = PROJECT_ROOT / "models/keypoint_detection/keydetection.pt"
SEG_MODEL = PROJECT_ROOT / "models/segmentation/seg_best.pt"
OUT_DIR = Path(__file__).resolve().parent

SAMPLE_INDICES = [0, 50, 100, 150, 175]

# --- 超参 ---
WIENER_KSIZE = 5               # 维纳滤波窗口
RING_RADIUS = 24               # 14 -> 24, 加大膨胀范围
VAR_KSIZE = 9                  # 局部方差窗口
VAR_THRESH = 200.0             # 维纳降噪后噪声方差变小, 阈值略放宽
COLOR_KSIZE = 5                # LAB 平滑窗口
COLOR_DIST_THRESH = 20.0       # 相对前次 18 放宽 (匹配更大 ring)
INNER_SAMPLE_LIMIT = 3000


# ============================================================
#  维纳滤波 (仅 bbox 内)
# ============================================================

def wiener_filter_bbox(
    img_bgr: np.ndarray,
    cube_bbox,
    wiener_ksize: int = WIENER_KSIZE,
) -> np.ndarray:
    """只对 cube_bbox 内做维纳滤波, bbox 外保持原图。"""
    if cube_bbox is None:
        return img_bgr.copy()
    x, y, w, h = cube_bbox
    H, W = img_bgr.shape[:2]
    x0, y0 = max(0, x), max(0, y)
    x1, y1 = min(W, x + w), min(H, y + h)
    if x1 <= x0 or y1 <= y0:
        return img_bgr.copy()

    out = img_bgr.copy()
    roi = img_bgr[y0:y1, x0:x1].astype(np.float64)
    filtered = np.empty_like(roi)
    for c in range(3):
        filtered[:, :, c] = wiener(roi[:, :, c], mysize=wiener_ksize)
    filtered = np.nan_to_num(filtered, nan=0.0, posinf=255.0, neginf=0.0)
    out[y0:y1, x0:x1] = np.clip(filtered, 0, 255).astype(np.uint8)
    return out


# ============================================================
#  局部方差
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
    return ((dilated > 0) & (cube_mask == 0)).astype(np.uint8) * 255


# ============================================================
#  方差膨胀 / 颜色膨胀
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


def color_grow(
    image_bgr: np.ndarray, cube_mask: np.ndarray
) -> Tuple[np.ndarray, np.ndarray]:
    img_lab = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    img_lab_smooth = cv2.boxFilter(img_lab, ddepth=-1, ksize=(COLOR_KSIZE, COLOR_KSIZE))

    inner_ys, inner_xs = np.where(cube_mask > 0)
    if len(inner_ys) == 0:
        return cube_mask.copy(), np.zeros_like(cube_mask)

    n_sample = min(INNER_SAMPLE_LIMIT, len(inner_ys))
    rng = np.random.default_rng(seed=42)
    pick = rng.choice(len(inner_ys), n_sample, replace=False)
    inner_samples = img_lab_smooth[inner_ys[pick], inner_xs[pick]]

    ring = compute_ring(cube_mask)
    ring_ys, ring_xs = np.where(ring > 0)
    if len(ring_ys) == 0:
        return cube_mask.copy(), ring

    ring_pixels = img_lab_smooth[ring_ys, ring_xs]
    tree = cKDTree(inner_samples)
    min_dists, _ = tree.query(ring_pixels, k=1)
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


def panel_input(img_bgr, cube_mask, cube_bbox, blur_val):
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
        "panel A / original cube_mask + bbox",
        f"mask px = {int((cube_mask > 0).sum())}",
        f"blur(VarLap) = {blur_val:.1f}",
    ])
    return vis


def panel_wiener(filtered_img, cube_bbox):
    vis = filtered_img.copy()
    if cube_bbox is not None:
        x, y, w, h = cube_bbox
        cv2.rectangle(vis, (x, y), (x + w, y + h), (0, 255, 255), 2)
    _hud(vis, [
        "panel B / Wiener filtered (bbox only)",
        f"window = {WIENER_KSIZE}x{WIENER_KSIZE}",
        "yellow box = filter region",
    ])
    return vis


def panel_grown(img_bgr, orig_mask, grown_mask, label, new_color, extra_lines=None):
    base = (img_bgr * 0.55).astype(np.uint8)
    overlay = base.copy()
    overlay[orig_mask > 0] = (60, 180, 60)
    base = cv2.addWeighted(overlay, 0.45, base, 0.55, 0)
    new_pixels = (grown_mask > 0) & (orig_mask == 0)
    overlay = base.copy()
    overlay[new_pixels] = new_color
    base = cv2.addWeighted(overlay, 0.65, base, 0.35, 0)
    contours, _ = cv2.findContours(grown_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(base, contours, -1, (255, 255, 255), 1)
    n_new = int(new_pixels.sum())
    n_orig = int((orig_mask > 0).sum())
    pct = (n_new / max(n_orig, 1)) * 100
    lines = [
        f"panel / {label}",
        f"green = original mask",
        f"colored = newly grown (Wiener+grow)",
        f"new = {n_new} (+{pct:.1f}%)",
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

        # 1. 维纳滤波 (在 bbox 内)
        filtered_img = wiener_filter_bbox(img_bgr, obs.cube_bbox)

        # 2. blur 度量 (基于原图)
        roi = obs.cube_mask > 0
        if roi.sum() > 100:
            lap = cv2.Laplacian(img_gray, cv2.CV_64F)
            blur_val = float(lap[roi].var())
        else:
            blur_val = float("nan")

        # 3. 基于滤波后图像做膨胀
        grown_var, _ring, _var = variance_grow(filtered_img, obs.cube_mask)
        grown_col, _ring2 = color_grow(filtered_img, obs.cube_mask)

        # 4. YOLO corner mask 命中
        if obs.corners_2d is not None and len(obs.corners_2d) > 0:
            ys = obs.corners_2d[:, 1].astype(int).clip(0, obs.cube_mask.shape[0] - 1)
            xs = obs.corners_2d[:, 0].astype(int).clip(0, obs.cube_mask.shape[1] - 1)
            in_orig = int((obs.cube_mask[ys, xs] > 0).sum())
            in_var = int((grown_var[ys, xs] > 0).sum())
            in_col = int((grown_col[ys, xs] > 0).sum())
            n_corners = len(obs.corners_2d)
        else:
            in_orig = in_var = in_col = n_corners = 0

        p1 = panel_input(img_bgr, obs.cube_mask, obs.cube_bbox, blur_val)
        p2 = panel_wiener(filtered_img, obs.cube_bbox)
        p3 = panel_grown(
            filtered_img, obs.cube_mask, grown_var,
            f"variance grow (R={RING_RADIUS})",
            (180, 80, 255),
            extra_lines=[f"corners inside: {in_var}/{n_corners}"],
        )
        p4 = panel_grown(
            filtered_img, obs.cube_mask, grown_col,
            f"color grow (R={RING_RADIUS})",
            (0, 165, 255),
            extra_lines=[f"corners inside: {in_col}/{n_corners}"],
        )

        scale = 0.5
        panels = [cv2.resize(p, None, fx=scale, fy=scale) for p in (p1, p2, p3, p4)]
        grid = make_panel_grid(panels)
        out_path = OUT_DIR / f"grow_w_{idx:03d}_{img_path.stem[-12:]}.jpg"
        cv2.imwrite(str(out_path), grid, [int(cv2.IMWRITE_JPEG_QUALITY), 88])

        n_orig = int(roi.sum())
        n_var_new = int(((grown_var > 0) & ~roi).sum())
        n_col_new = int(((grown_col > 0) & ~roi).sum())
        print(f"\n[{idx:03d}] {img_path.name}")
        print(f"  blur(VarLap)      = {blur_val:.1f}")
        print(f"  orig mask px      = {n_orig:>7d}")
        print(f"  variance grow new = {n_var_new:>7d}  (+{n_var_new / max(n_orig, 1) * 100:.1f}%)")
        print(f"  color grow new    = {n_col_new:>7d}  (+{n_col_new / max(n_orig, 1) * 100:.1f}%)")
        print(f"  corners in orig/var/color = {in_orig}/{in_var}/{in_col}  of {n_corners}")
        print(f"  saved -> {out_path}")


if __name__ == "__main__":
    main()
