"""验证 `core.shared.mask_refiner.refine_cube_mask` 工具。

目标: 在 batch/015 5 张样张上跑工具, 复核 YOLO 角点命中率 (应得 17/18 = 94%),
与原始内联实现 (test_mask_grow_wiener.py) 保持一致。

输出: refine_tool_<idx>_*.jpg (2x2 grid: 原图+原mask / 精修后mask / 方差热图 / 角点命中)

运行:
    conda activate cube_visualization
    python test/module_c_pose/development/solver_lab/test_mask_refine_tool.py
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


BATCH_DIR = Path(
    "/Users/tcy/Documents/God_s_EyE/Rubiks_RealDatalabel_Pipeline/02_workspace/batch/015"
)
KP_MODEL = PROJECT_ROOT / "models/keypoint_detection/keydetection.pt"
SEG_MODEL = PROJECT_ROOT / "models/segmentation/seg_best.pt"
OUT_DIR = Path(__file__).resolve().parent

SAMPLE_INDICES = [0, 50, 100, 150, 175]


def _hud(img, lines):
    for i, line in enumerate(lines):
        y = 28 + i * 24
        cv2.putText(img, line, (12, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 3)
        cv2.putText(img, line, (12, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)


def panel_input(img_bgr, cube_mask, cube_bbox, in_orig, n_corners):
    vis = img_bgr.copy()
    overlay = vis.copy()
    overlay[cube_mask > 0] = (80, 200, 80)
    vis = cv2.addWeighted(overlay, 0.32, vis, 0.68, 0)
    if cube_bbox is not None:
        x, y, w, h = cube_bbox
        cv2.rectangle(vis, (x, y), (x + w, y + h), (0, 255, 255), 2)
    _hud(vis, [
        "panel A / original cube_mask",
        f"mask px = {int((cube_mask > 0).sum())}",
        f"corners in orig mask = {in_orig}/{n_corners}",
    ])
    return vis


def panel_refined(img_bgr, orig_mask, refined_mask, in_refined, n_corners, corners_2d):
    base = (img_bgr * 0.55).astype(np.uint8)
    overlay = base.copy()
    overlay[orig_mask > 0] = (60, 180, 60)
    base = cv2.addWeighted(overlay, 0.45, base, 0.55, 0)
    new_pixels = (refined_mask > 0) & (orig_mask == 0)
    overlay = base.copy()
    overlay[new_pixels] = (180, 80, 255)
    base = cv2.addWeighted(overlay, 0.65, base, 0.35, 0)
    if corners_2d is not None:
        for (cx, cy) in corners_2d.astype(int):
            cv2.circle(base, (cx, cy), 6, (0, 255, 255), 2)
    contours, _ = cv2.findContours(refined_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(base, contours, -1, (255, 255, 255), 1)
    n_new = int(new_pixels.sum())
    n_orig = int((orig_mask > 0).sum())
    pct = (n_new / max(n_orig, 1)) * 100
    _hud(base, [
        "panel B / refined_mask (tool)",
        f"green = orig, purple = grown",
        f"new = {n_new} (+{pct:.1f}%)",
        f"corners in refined = {in_refined}/{n_corners}",
    ])
    return base


def panel_var_heat(img_bgr, var_map, ring, var_thresh=200.0):
    vmax = float(np.percentile(var_map, 99.5))
    vmax = max(vmax, 1.0)
    var_norm = np.clip(var_map / vmax * 255, 0, 255).astype(np.uint8)
    heat = cv2.applyColorMap(var_norm, cv2.COLORMAP_INFERNO)
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    base = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    base = (base * 0.4).astype(np.uint8)
    vis = cv2.addWeighted(base, 0.35, heat, 0.65, 0)
    contours, _ = cv2.findContours(ring, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(vis, contours, -1, (0, 255, 255), 1)
    _hud(vis, [
        "panel C / local var heatmap (post-Wiener)",
        f"p99.5 = {vmax:.0f}, thresh = {var_thresh:.0f}",
        "yellow contour = grow ring",
    ])
    return vis


def panel_score_heat(img_bgr, score_map_u8, ring, adaptive_thresh, score_range):
    """v3b 新增: 综合评分热图 (panel D)。"""
    heat = cv2.applyColorMap(score_map_u8, cv2.COLORMAP_VIRIDIS)
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    base = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    base = (base * 0.3).astype(np.uint8)
    vis = cv2.addWeighted(base, 0.3, heat, 0.7, 0)
    contours, _ = cv2.findContours(ring, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(vis, contours, -1, (0, 255, 255), 1)
    s_min, s_max = score_range
    # 阈值在 u8 中的位置
    if s_max > s_min:
        thresh_u8 = int(np.clip((adaptive_thresh - s_min) / (s_max - s_min) * 255, 0, 255))
    else:
        thresh_u8 = 128
    _hud(vis, [
        "panel D / v3b weighted score heatmap",
        f"adaptive_thresh = {adaptive_thresh:.2f}",
        f"score_range = [{s_min:.2f}, {s_max:.2f}]",
        f"u8 thresh ≈ {thresh_u8}",
        "yellow contour = grow ring",
    ])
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


def main():
    imgs = sorted(BATCH_DIR.glob("*.jpg"))
    if not imgs:
        raise FileNotFoundError(f"未在 {BATCH_DIR} 找到 .jpg 文件")

    detector = YOLODetector(str(KP_MODEL), conf_threshold=0.25)
    segmenter = YOLOCubeSegmenter(str(SEG_MODEL), conf_threshold=0.25)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    total_in_orig = total_in_refined = total_corners = 0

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

        # ★ 调用工具 ★
        refined, dbg = refine_cube_mask(
            img_bgr, obs.cube_mask, obs.cube_bbox, return_debug=True
        )

        # 角点命中
        if obs.corners_2d is not None and len(obs.corners_2d) > 0:
            ys = obs.corners_2d[:, 1].astype(int).clip(0, obs.cube_mask.shape[0] - 1)
            xs = obs.corners_2d[:, 0].astype(int).clip(0, obs.cube_mask.shape[1] - 1)
            in_orig = int((obs.cube_mask[ys, xs] > 0).sum())
            in_refined = int((refined[ys, xs] > 0).sum())
            n_corners = len(obs.corners_2d)
        else:
            in_orig = in_refined = n_corners = 0

        total_in_orig += in_orig
        total_in_refined += in_refined
        total_corners += n_corners

        p1 = panel_input(img_bgr, obs.cube_mask, obs.cube_bbox, in_orig, n_corners)
        p2 = panel_refined(img_bgr, obs.cube_mask, refined, in_refined, n_corners, obs.corners_2d)
        p3 = panel_var_heat(dbg["filtered_bgr"], dbg["var_map"], dbg["ring"])
        p4 = panel_score_heat(
            dbg["filtered_bgr"], dbg["score_map"], dbg["ring"],
            dbg.get("adaptive_thresh", 0.0), dbg.get("score_range", (-1.0, 1.0))
        )

        scale = 0.5
        panels = [cv2.resize(p, None, fx=scale, fy=scale) for p in (p1, p2, p3, p4)]
        grid = make_grid(panels)
        out_path = OUT_DIR / f"refine_tool_{idx:03d}_{img_path.stem[-12:]}.jpg"
        cv2.imwrite(str(out_path), grid, [int(cv2.IMWRITE_JPEG_QUALITY), 88])

        print(f"[{idx:03d}] {img_path.name}  corners orig/refined = {in_orig}/{in_refined} of {n_corners}  -> {out_path.name}")

    print("\n=== summary ===")
    print(f"orig    mask hit:  {total_in_orig}/{total_corners}  ({total_in_orig / max(total_corners, 1) * 100:.1f}%)")
    print(f"refined mask hit:  {total_in_refined}/{total_corners}  ({total_in_refined / max(total_corners, 1) * 100:.1f}%)")


if __name__ == "__main__":
    main()
