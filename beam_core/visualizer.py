"""可视化工具: 展开图、感知结果、对比网格.

为 StateSyncAgent 提供 OpenCV 渲染:
    - draw_unfolded_net: 魔方平面展开图 (十字形, 6面54色块)
    - draw_e2e_visualization: 感知管线 E2E 可视化
    - draw_comparison_grid: 虚拟 vs 观测 并排对比
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Dict, List, Optional

import cv2
import numpy as np

_PERCEPTION_ROOT = Path(__file__).resolve().parents[2] / "rubiks-cube-perception"
sys.path.insert(0, str(_PERCEPTION_ROOT))

from core.utils import (
    facelet_positions_with_morphology,
    facelet_uv_axes_with_morphology,
    project_facelet_polygon,
    visible_faces,
    FACELET_TO_FACE,
    FACE_NORMALS,
    model_edges_3d,
)

COLOR_BGR: Dict[int, tuple] = {
    0: (255, 255, 255), 1: (50, 240, 240), 2: (60, 200, 60),
    3: (200, 90, 60),   4: (80, 80, 255),  5: (50, 165, 240), 7: (100, 100, 100),
}
COLOR_NAMES = {0: 'W', 1: 'Y', 2: 'G', 3: 'B', 4: 'R', 5: 'O', 7: '?'}
FACE_NAMES = ['U', 'R', 'F', 'D', 'L', 'B']
FACE_RANGES = [range(0, 9), range(9, 18), range(18, 27),
               range(27, 36), range(36, 45), range(45, 54)]

CELL, GAP, LABEL_H = 56, 4, 28

LAYOUT = {'U': (1, 0), 'L': (0, 1), 'F': (1, 1), 'R': (2, 1), 'B': (3, 1), 'D': (1, 2)}


def _draw_face(img, colors, face_name, top_left_x, top_left_y):
    font = cv2.FONT_HERSHEY_SIMPLEX
    label = face_name
    (tw, th), _ = cv2.getTextSize(label, font, 0.55, 2)
    lx = top_left_x + (3 * CELL - tw) // 2
    ly = top_left_y - 6
    cv2.putText(img, label, (lx, ly), font, 0.55, (0, 0, 0), 4, cv2.LINE_AA)
    cv2.putText(img, label, (lx, ly), font, 0.55, (220, 220, 220), 2, cv2.LINE_AA)

    frange = FACE_RANGES[FACE_NAMES.index(face_name)]
    for local_i, global_i in enumerate(frange):
        r0, c = local_i // 3, local_i % 3
        r = r0
        x = top_left_x + c * CELL
        y = top_left_y + LABEL_H + r * CELL
        color_id = colors[global_i]
        bgr = COLOR_BGR.get(color_id, (100, 100, 100))
        cv2.rectangle(img, (x + 1, y + 1), (x + CELL - 1, y + CELL - 1), bgr, -1)
        cv2.rectangle(img, (x, y), (x + CELL, y + CELL), (60, 60, 60), 1)
        id_str = str(global_i)
        cv2.putText(img, id_str, (x + 3, y + 14), font, 0.32, (0, 0, 0), 2, cv2.LINE_AA)
        cv2.putText(img, id_str, (x + 3, y + 14), font, 0.32, (255, 255, 255), 1, cv2.LINE_AA)


def draw_unfolded_net(colors: List[int], title: str = "Cube Net",
                      highlight_diffs: Optional[List[int]] = None) -> np.ndarray:
    """绘制魔方平面展开图 (十字形)."""
    if highlight_diffs is None:
        highlight_diffs = []

    n_cols, n_rows = 4, 3
    img_w = n_cols * 3 * CELL + (n_cols - 1) * GAP + 40
    img_h = n_rows * (LABEL_H + 3 * CELL) + (n_rows - 1) * GAP + 60 + 40
    img = np.full((img_h, img_w, 3), 50, dtype=np.uint8)

    font = cv2.FONT_HERSHEY_SIMPLEX
    (tw, th), _ = cv2.getTextSize(title, font, 0.7, 2)
    cv2.putText(img, title, ((img_w - tw) // 2, 30), font, 0.7, (0, 0, 0), 4, cv2.LINE_AA)
    cv2.putText(img, title, ((img_w - tw) // 2, 30), font, 0.7, (220, 220, 220), 2, cv2.LINE_AA)

    for face_name, (col, row) in LAYOUT.items():
        x = 20 + col * (3 * CELL + GAP)
        y = 60 + row * (LABEL_H + 3 * CELL + GAP)
        _draw_face(img, colors, face_name, x, y)

    for idx in highlight_diffs:
        for fname, frange in zip(FACE_NAMES, FACE_RANGES):
            if idx in frange:
                local_i = idx - frange.start
                r, c = local_i // 3, local_i % 3
                col, row = LAYOUT[fname]
                x = 20 + col * (3 * CELL + GAP) + c * CELL
                y = 60 + row * (LABEL_H + 3 * CELL + GAP) + LABEL_H + r * CELL
                cv2.rectangle(img, (x, y), (x + CELL, y + CELL), (0, 0, 255), 3)
                break
    return img


def draw_e2e_visualization(obs, K, title: str = "Perception E2E") -> np.ndarray:
    """绘制感知管线 E2E 可视化 (2×2 布局)."""
    img_bgr = obs.image_bgr
    H, W = img_bgr.shape[:2]

    p1 = img_bgr.copy()
    if obs.cube_mask is not None:
        p1[obs.cube_mask > 0] = (80, 80, 255)
    p1 = cv2.addWeighted(p1, 0.25, img_bgr, 0.75, 0)

    p2 = img_bgr.copy()
    if obs.rvec is not None and obs.colors_array is not None:
        positions = facelet_positions_with_morphology(obs.axis, obs.theta1_deg, obs.theta2_deg)
        uv = facelet_uv_axes_with_morphology(obs.axis, obs.theta1_deg, obs.theta2_deg)
        R_mat, _ = cv2.Rodrigues(obs.rvec)
        vis_faces_set = visible_faces(obs.rvec)
        for i in range(54):
            face = FACELET_TO_FACE[i]
            if face not in vis_faces_set:
                continue
            n_cam = R_mat @ FACE_NORMALS[face]
            if n_cam[2] >= -1e-3:
                continue
            poly = project_facelet_polygon(positions[i], uv[i, 0], uv[i, 1],
                                           obs.rvec, obs.tvec, K)
            if poly is None:
                continue
            cx = int(np.mean(poly[:, 0]))
            cy = int(np.mean(poly[:, 1]))
            bgr = COLOR_BGR.get(obs.colors_array[i], (100, 100, 100))
            cv2.polylines(p2, [np.int32(poly)], True, (255, 255, 255), 1, cv2.LINE_AA)
            cv2.circle(p2, (cx, cy), 10, bgr, -1)
            cv2.circle(p2, (cx, cy), 12, (0, 0, 0), 2)
            label = str(i)
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.4, 1)
            cv2.putText(p2, label, (cx - tw // 2, cy - 14), cv2.FONT_HERSHEY_SIMPLEX,
                        0.4, (0, 0, 0), 3, cv2.LINE_AA)
            cv2.putText(p2, label, (cx - tw // 2, cy - 14), cv2.FONT_HERSHEY_SIMPLEX,
                        0.4, (255, 255, 255), 1, cv2.LINE_AA)

    p3 = img_bgr.copy()
    if obs.rvec is not None:
        edges_3d, normals_3d = model_edges_3d(obs.axis, obs.theta1_deg, obs.theta2_deg)
        R_mat2, _ = cv2.Rodrigues(obs.rvec)
        n_cam = normals_3d @ R_mat2.T
        vis_mask = n_cam[:, 2] < -1e-3
        vis_idx = np.where(vis_mask)[0]
        if len(vis_idx) > 0:
            pts_3d = edges_3d[vis_idx].reshape(-1, 3)
            pts_2d, _ = cv2.projectPoints(pts_3d, obs.rvec, obs.tvec, K, None)
            edges_2d = pts_2d.reshape(-1, 2, 2)
            for (p1e, p2e) in edges_2d.astype(int):
                cv2.line(p3, tuple(p1e), tuple(p2e), (0, 0, 0), 1, cv2.LINE_AA)

    p4 = np.zeros_like(img_bgr)
    n_visible = sum(1 for c in obs.colors_array if c != 7) if obs.colors_array is not None else 0
    lines_hud = [f"frame={obs.frame_id}", f"visible={n_visible}/54"]
    if obs.theta1_deg is not None:
        lines_hud.append(f"theta=({obs.theta1_deg:+.1f},{obs.theta2_deg:+.1f})")
    lines_hud.append("")
    lines_hud.append("Color grid:")
    if obs.colors_array is not None:
        for fname, frange in zip(FACE_NAMES, FACE_RANGES):
            row = [COLOR_NAMES.get(obs.colors_array[i], '?') for i in frange]
            lines_hud.append(f"  {fname}: {' '.join(row[0:3])} | {' '.join(row[3:6])} | {' '.join(row[6:9])}")
    y0 = 30
    for j, txt in enumerate(lines_hud):
        y = y0 + j * 24
        cv2.putText(p4, txt, (15, y), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (40, 40, 40), 3)
        cv2.putText(p4, txt, (15, y), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (200, 200, 200), 1)

    def _label(img, text):
        cv2.putText(img, text, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 0), 4)
        cv2.putText(img, text, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2)
        return img

    p1, p2, p3, p4 = map(_label, [p1, p2, p3, p4],
                         ["A / refined mask", "B / facelet colors",
                          "C / solved edges", "D / HUD"])

    p1s = cv2.resize(p1, (W // 2, H // 2))
    p2s = cv2.resize(p2, (W // 2, H // 2))
    p3s = cv2.resize(p3, (W // 2, H // 2))
    p4s = cv2.resize(p4, (W // 2, H // 2))

    grid = np.zeros((H, W, 3), dtype=np.uint8)
    grid[:H//2, :W//2] = p1s
    grid[:H//2, W//2:] = p2s
    grid[H//2:, :W//2] = p3s
    grid[H//2:, W//2:] = p4s
    return grid


def draw_comparison_grid(result, K) -> np.ndarray:
    """绘制虚拟状态 vs 对齐后观测的并排对比."""
    virtual_colors = result.virtual_colors
    observed_colors = result.observed_colors
    aligned_obs = result.aligned_observed
    geo_to_virt = result.geo_to_virt or {}
    obs = result.frame_obs

    # 用对齐后的观测来画展开图和高亮差异
    display_obs = aligned_obs if aligned_obs is not None else observed_colors
    # D face convention fix: 3D model row0=B-adjacent, engine row0=F-adjacent
    if display_obs:
        display_obs = list(display_obs)
        display_obs[27:30], display_obs[33:36] = display_obs[33:36], display_obs[27:30]

    # 差异高亮: 对齐后 virtual vs aligned_obs
    diff_indices = []
    if display_obs:
        for i in range(54):
            if display_obs[i] != 7 and display_obs[i] != virtual_colors[i]:
                diff_indices.append(i)

    # 左侧: 虚拟状态展开图
    net_virtual = draw_unfolded_net(virtual_colors, title="Virtual State (Scramble)",
                                    highlight_diffs=diff_indices)

    # 中间: 对齐后观测展开图
    align_subtitle = []
    for geo_f, virt_f in sorted(geo_to_virt.items()):
        align_subtitle.append(f"{geo_f}→{virt_f}")
    obs_title = "Aligned Observed" + (f" ({', '.join(align_subtitle)})" if align_subtitle else "")
    net_observed = draw_unfolded_net(display_obs, title=obs_title,
                                     highlight_diffs=diff_indices)

    # 右侧: 感知 E2E
    if obs is not None and obs.rvec is not None and obs.colors_array is not None:
        e2e_img = draw_e2e_visualization(obs, K)
    else:
        e2e_img = np.full((480, 640, 3), 50, dtype=np.uint8)
        cv2.putText(e2e_img, "Perception Failed", (50, 240),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 2)

    # 下方: 差异报告文字
    report_lines = result.diff_report.split('\n')
    report_h = max(400, 32 + len(report_lines) * 22)
    report_img = np.full((report_h, 800, 3), 40, dtype=np.uint8)

    font = cv2.FONT_HERSHEY_SIMPLEX
    (tw, th), _ = cv2.getTextSize("Diff Report", font, 0.65, 2)
    cv2.putText(report_img, "Diff Report", ((800 - tw) // 2, 28), font, 0.65,
                (0, 0, 0), 3, cv2.LINE_AA)
    cv2.putText(report_img, "Diff Report", ((800 - tw) // 2, 28), font, 0.65,
                (220, 220, 220), 1, cv2.LINE_AA)

    y = 56
    for line in report_lines:
        if y + 20 > report_h - 10:
            break
        color = (100, 180, 255) if line.startswith("⚠") else (180, 180, 180)
        cv2.putText(report_img, line, (20, y), font, 0.4, color, 1, cv2.LINE_AA)
        y += 22

    # 拼接: 上方三图并排, 高度和宽度对齐
    top_h = max(net_virtual.shape[0], net_observed.shape[0], e2e_img.shape[0])
    net_virtual = cv2.resize(net_virtual, (net_virtual.shape[1] * top_h // net_virtual.shape[0], top_h))
    net_observed = cv2.resize(net_observed, (net_observed.shape[1] * top_h // net_observed.shape[0], top_h))
    e2e_img = cv2.resize(e2e_img, (e2e_img.shape[1] * top_h // e2e_img.shape[0], top_h))

    top_row = np.hstack([net_virtual, net_observed, e2e_img])

    if report_img.shape[1] != top_row.shape[1]:
        report_img = cv2.resize(report_img, (top_row.shape[1], report_img.shape[0]))

    return np.vstack([top_row, report_img])
