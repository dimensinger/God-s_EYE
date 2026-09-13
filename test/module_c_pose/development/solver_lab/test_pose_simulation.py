"""Step 3/4 闭环验证: 前向建模 → 模拟 YOLO 观测 → solve_pose_v1 → 误差汇报.

8 个 GT 预设 × 3 随机种子 = 24 trials. 每 trial:
    1. 给定 (rvec_gt, tvec_gt, θ₁_gt, θ₂_gt), 通过前向建模生成:
       - 完整的 6 中心 + 8 角 + 216 边 投影
       - 取可见子集 (occlusion cull)
       - 模拟 YOLO 丢点 + ~3-5 px 抖动 → yolo_centers, yolo_corners
       - 模拟 Hough segs (端点 ~10 px 抖动)
       - cube_bbox 从 GT 投影的 8 角 min/max 取 (mimics YOLO 'cube' bbox)
    2. 调用 core.module_c_pose.geometry_pnp.solve_pose_v1(...)
    3. 计算 rvec_err_deg / tvec_err_pct / θ_err_deg, 判 pass
    4. 4-panel 可视化 (1920×1080):
       - TL: GT 投影 + 模拟观测
       - TR: 解算结果 投影 + 同一观测
       - BL: 误差矢量叠加
       - BR: HUD 文本 + cost 拆分

通过门槛: ≥90% trials 同时满足 rvec_err<5° ∧ tvec_err<5% ∧ θ_err<2°.

输出: pose_sim_<GT_label>_seed<n>.png 到本目录, 共 24 张.
运行:
    conda activate cube_visualization
    python test/module_c_pose/development/solver_lab/test_pose_simulation.py
"""

from __future__ import annotations

import math
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(PROJECT_ROOT))

from core.module_c_pose.geometry_pnp import (
    line_angle_bucket,
    solve_pose_v1,
)
from core.shared import (
    CENTERS_3D,
    CORNER_NAMES,
    FACE_ID_TO_LETTER,
    camera_matrix,
    get_dynamic_corners,
    model_edges_3d,
    visible_faces,
)


OUT_DIR = Path(__file__).resolve().parent
IMG_W, IMG_H = 1920, 1080
PANEL_W, PANEL_H = 960, 540

# Color → face (与 geometry_pnp 一致)
_COLOR_TO_FACE = {'G': 'F', 'B': 'B', 'R': 'R', 'O': 'L', 'W': 'U', 'Y': 'D'}
CORNER_ADJACENT_FACES = {
    name: tuple(_COLOR_TO_FACE[c] for c in name.split('_')) for name in CORNER_NAMES
}

FACE_BGR = {
    'U': (255, 255, 255), 'D': (50, 240, 240),
    'F': (60, 200, 60),  'B': (200, 90, 60),
    'L': (50, 165, 240), 'R': (80, 80, 255),
}


# ---------------------------------------------------------------------------
# 误差计算
# ---------------------------------------------------------------------------

def rvec_angular_error_deg(rvec_a: np.ndarray, rvec_b: np.ndarray) -> float:
    Ra, _ = cv2.Rodrigues(rvec_a)
    Rb, _ = cv2.Rodrigues(rvec_b)
    R_diff = Ra @ Rb.T
    cos_a = (np.trace(R_diff) - 1.0) / 2.0
    cos_a = float(np.clip(cos_a, -1.0, 1.0))
    return math.degrees(math.acos(cos_a))


# 立方体的 24 个旋转对称 (proper rotations, 即 octahedral group O = SO(3) ∩ 立方体对称).
# 不含 cube-local 颜色信息时, 这 24 个旋转 R_sym 使得 chamfer 损失看不出差别.
# 用法: 比较 (rvec_solved, rvec_gt) 时, 取 min over R_sym 的角度误差.
def _cube_symmetry_rotations() -> List[np.ndarray]:
    """生成立方体的 24 个 proper rotations (3×3 matrices), 含 identity."""
    rots: List[np.ndarray] = []
    # 6 face-normal 轴 × 4 个 (0/90/180/270 度) 旋转 = 24, 但去重后 = 24.
    # 简单方法: 枚举所有 (signed_basis) 排列 → 24 个有效旋转矩阵.
    axes = [np.eye(3)[:, i] for i in range(3)]  # +X, +Y, +Z 轴的单位向量
    signs = [+1, -1]
    seen = set()
    for ai in range(3):
        for aj in range(3):
            if aj == ai:
                continue
            for ak in range(3):
                if ak == ai or ak == aj:
                    continue
                for si in signs:
                    for sj in signs:
                        for sk in signs:
                            M = np.zeros((3, 3))
                            M[:, 0] = si * axes[ai]
                            M[:, 1] = sj * axes[aj]
                            M[:, 2] = sk * axes[ak]
                            if abs(np.linalg.det(M) - 1.0) > 1e-6:
                                continue  # 反射, 跳过
                            key = tuple(M.flatten().round(3).tolist())
                            if key in seen:
                                continue
                            seen.add(key)
                            rots.append(M)
    assert len(rots) == 24, f"expected 24 rotations, got {len(rots)}"
    return rots


_CUBE_SYMMETRIES: List[np.ndarray] = _cube_symmetry_rotations()


def rvec_error_mod_symmetry(rvec_solved: np.ndarray, rvec_gt: np.ndarray) -> Tuple[float, int]:
    """返回 (min_angular_err_deg, best_sym_idx).

    在 24 个立方体对称里, 找最接近 rvec_solved 的等价 GT pose.

    Body-frame 对称: 立方体内部旋转 σ ∈ G_24 不改变投影, 因为相机不知道颜色.
    R_extrinsic 把 object 点送到 camera 帧: P_cam = R @ p + t. 若先把 object
    内部转 σ (σ 把立方体映射到自己), 新的 extrinsic 是 R @ σ — 同样的图像.
    所以 R ≡ R @ σ, 等价类 {R_gt @ σ : σ ∈ G_24}, 距离 min_σ angular(R_solved, R_gt @ σ).
    """
    R_solved, _ = cv2.Rodrigues(rvec_solved)
    R_gt, _ = cv2.Rodrigues(rvec_gt)
    best = (math.inf, -1)
    for i, R_sym in enumerate(_CUBE_SYMMETRIES):
        R_eq = R_gt @ R_sym
        R_diff = R_solved @ R_eq.T
        cos_a = (np.trace(R_diff) - 1.0) / 2.0
        cos_a = float(np.clip(cos_a, -1.0, 1.0))
        ang = math.degrees(math.acos(cos_a))
        if ang < best[0]:
            best = (ang, i)
    return best


def theta_error_mod_symmetry(
    sol_t1_deg: float, sol_t2_deg: float,
    gt_t1_deg: float, gt_t2_deg: float,
) -> float:
    """θ₁/θ₂ 在 U↔D 翻转下可互换. 取 4 种组合的最小 max-diff:
        (θ₁_s vs θ₁_gt, θ₂_s vs θ₂_gt)       [identity]
        (θ₁_s vs -θ₂_gt, θ₂_s vs -θ₁_gt)     [U↔D swap]
        + 各自加 sign flip (有些对称含镜像)
    """
    candidates: List[Tuple[float, float]] = [
        (gt_t1_deg, gt_t2_deg),
        (-gt_t2_deg, -gt_t1_deg),
        (-gt_t1_deg, -gt_t2_deg),
        (gt_t2_deg, gt_t1_deg),
    ]
    best = math.inf
    for c1, c2 in candidates:
        e = max(abs(sol_t1_deg - c1), abs(sol_t2_deg - c2))
        if e < best:
            best = e
    return best


def tvec_pct_error(tvec_a: np.ndarray, tvec_b: np.ndarray) -> float:
    return float(np.linalg.norm(tvec_a.flatten() - tvec_b.flatten()) /
                 max(np.linalg.norm(tvec_b.flatten()), 1e-6))


# ---------------------------------------------------------------------------
# 可见性
# ---------------------------------------------------------------------------

def _visible_centers(rvec: np.ndarray) -> np.ndarray:
    R_mat, _ = cv2.Rodrigues(rvec)
    centers_cam = CENTERS_3D @ R_mat.T
    return np.where(centers_cam[:, 2] < -1e-3)[0]


def _visible_corners(rvec: np.ndarray) -> np.ndarray:
    vis_face_set = visible_faces(rvec)
    out = []
    for i, name in enumerate(CORNER_NAMES):
        if any(f in vis_face_set for f in CORNER_ADJACENT_FACES[name]):
            out.append(i)
    return np.array(out, dtype=int)


def _visible_edges(rvec: np.ndarray, theta1: float, theta2: float) -> Tuple[np.ndarray, np.ndarray]:
    edges_3d, normals_3d = model_edges_3d('z', theta1, theta2)
    R_mat, _ = cv2.Rodrigues(rvec)
    n_cam = normals_3d @ R_mat.T
    vis = np.where(n_cam[:, 2] < -1e-3)[0]
    return edges_3d, vis


# ---------------------------------------------------------------------------
# 模拟 YOLO + Hough 观测
# ---------------------------------------------------------------------------

def simulate_observations(
    rvec_gt: np.ndarray,
    tvec_gt: np.ndarray,
    theta1: float,
    theta2: float,
    K: np.ndarray,
    seed: int,
    center_noise_px: float = 4.0,
    corner_noise_px: float = 4.0,
    hough_along_px: float = 8.0,   # 沿棱切向: 端点独立滑动 (Hough 端点不稳)
    hough_perp_px: float = 1.5,    # 法向: 整条线共享偏移 (Hough 方向稳, 跳桶率近 0)
    center_drop_prob: float = 0.3,
    corner_drop_prob: float = 0.4,
    edge_drop_prob: float = 0.25,
):
    rng = np.random.default_rng(seed)

    # === Centers ===
    vis_c = _visible_centers(rvec_gt)
    centers_2d_gt, _ = cv2.projectPoints(CENTERS_3D[vis_c], rvec_gt, tvec_gt, K, None)
    centers_2d_gt = centers_2d_gt.reshape(-1, 2)
    yolo_centers = []
    for c2d in centers_2d_gt:
        if rng.random() < center_drop_prob:
            continue
        yolo_centers.append(c2d + rng.normal(0, center_noise_px, size=2))
    if not yolo_centers:
        yolo_centers.append(centers_2d_gt[0] + rng.normal(0, center_noise_px, size=2))
    yolo_centers = np.array(yolo_centers, dtype=np.float64)

    # === Corners ===
    corners_3d_morph = get_dynamic_corners('z', theta1, theta2)
    vis_v = _visible_corners(rvec_gt)
    corners_2d_gt, _ = cv2.projectPoints(corners_3d_morph[vis_v], rvec_gt, tvec_gt, K, None)
    corners_2d_gt = corners_2d_gt.reshape(-1, 2)
    yolo_corners = []
    keep_decisions = rng.random(len(corners_2d_gt))
    for k, c2d in zip(keep_decisions, corners_2d_gt):
        if k < corner_drop_prob:
            continue
        yolo_corners.append(c2d + rng.normal(0, corner_noise_px, size=2))
    # 强制至少 3 个 corner (YOLO 实际经验 mean ≈ 4.5)
    if len(yolo_corners) < 3:
        n_force = 3 - len(yolo_corners)
        for c2d in corners_2d_gt[:n_force]:
            yolo_corners.append(c2d + rng.normal(0, corner_noise_px, size=2))
    yolo_corners = np.array(yolo_corners, dtype=np.float64)

    # === Hough edges ===
    edges_3d, vis_e = _visible_edges(rvec_gt, theta1, theta2)
    hough_segs: List[np.ndarray] = []
    hough_buckets: List[int] = []
    for ei in vis_e:
        if rng.random() < edge_drop_prob:
            continue
        pts_2d, _ = cv2.projectPoints(edges_3d[ei], rvec_gt, tvec_gt, K, None)
        pts_2d = pts_2d.reshape(2, 2)
        # 各向异性噪声: 方向稳 (perp 共享), 端点滑 (along 独立). 模拟 Hough 真实分布.
        direction = pts_2d[1] - pts_2d[0]
        norm = float(np.linalg.norm(direction))
        if norm < 1e-6:
            continue
        tangent = direction / norm
        perp = np.array([-tangent[1], tangent[0]], dtype=np.float64)
        perp_offset = rng.normal(0, hough_perp_px) * perp     # 整条线共享
        along1 = rng.normal(0, hough_along_px) * tangent
        along2 = rng.normal(0, hough_along_px) * tangent
        e1 = pts_2d[0] + along1 + perp_offset
        e2 = pts_2d[1] + along2 + perp_offset
        if np.linalg.norm(e2 - e1) < 4:
            continue
        seg = np.array([e1[0], e1[1], e2[0], e2[1]], dtype=np.float64)
        hough_segs.append(seg)
        hough_buckets.append(line_angle_bucket(seg))
    hough_segs_arr = np.array(hough_segs, dtype=np.float64) if hough_segs else np.empty((0, 4))
    hough_buckets_arr = np.array(hough_buckets, dtype=np.int32) if hough_buckets else np.empty((0,), dtype=np.int32)

    # === Bbox: 来自 GT 投影的 8 个 cube 角 (mimic YOLO 'cube' bbox) ===
    corners_for_bbox_3d = get_dynamic_corners('z', theta1, theta2)
    cube_2d_full, _ = cv2.projectPoints(corners_for_bbox_3d, rvec_gt, tvec_gt, K, None)
    cube_2d_full = cube_2d_full.reshape(-1, 2)
    x_min, y_min = cube_2d_full.min(axis=0)
    x_max, y_max = cube_2d_full.max(axis=0)
    margin = 8
    bbox = (
        int(round(x_min - margin)),
        int(round(y_min - margin)),
        int(round(x_max - x_min + 2 * margin)),
        int(round(y_max - y_min + 2 * margin)),
    )

    return {
        'yolo_centers': yolo_centers,
        'yolo_corners': yolo_corners,
        'hough_segs': hough_segs_arr,
        'hough_buckets': hough_buckets_arr,
        'cube_bbox': bbox,
        'centers_2d_gt': centers_2d_gt,
        'corners_2d_gt': corners_2d_gt,
        'vis_c': vis_c,
        'vis_v': vis_v,
    }


# ---------------------------------------------------------------------------
# 4-panel 可视化
# ---------------------------------------------------------------------------

def _draw_edges(canvas: np.ndarray, edges_3d: np.ndarray, vis_idx: np.ndarray,
                rvec: np.ndarray, tvec: np.ndarray, K: np.ndarray,
                base_color: Tuple[int, int, int], thickness: int = 1):
    pts_3d = edges_3d[vis_idx].reshape(-1, 3)
    pts_2d, _ = cv2.projectPoints(pts_3d, rvec, tvec, K, None)
    pts_2d = pts_2d.reshape(-1, 2, 2)
    for p1, p2 in pts_2d:
        cv2.line(canvas,
                 (int(round(p1[0])), int(round(p1[1]))),
                 (int(round(p2[0])), int(round(p2[1]))),
                 base_color, thickness, cv2.LINE_AA)


def _draw_keypoints(canvas: np.ndarray, pts_2d: np.ndarray, color: Tuple[int, int, int],
                    radius: int = 6, marker: str = 'circle'):
    for p in pts_2d:
        x, y = int(round(p[0])), int(round(p[1]))
        if marker == 'circle':
            cv2.circle(canvas, (x, y), radius, color, 2, cv2.LINE_AA)
        else:
            cv2.line(canvas, (x - radius, y - radius), (x + radius, y + radius), color, 2)
            cv2.line(canvas, (x - radius, y + radius), (x + radius, y - radius), color, 2)


def _draw_hough(canvas: np.ndarray, hough_segs: np.ndarray, color=(140, 140, 140), thickness=1):
    for seg in hough_segs:
        cv2.line(canvas,
                 (int(round(seg[0])), int(round(seg[1]))),
                 (int(round(seg[2])), int(round(seg[3]))),
                 color, thickness, cv2.LINE_AA)


def _put_lines(canvas: np.ndarray, lines: List[str], origin=(20, 30), step=28,
               color=(240, 240, 240), shadow=True, scale=0.6):
    for i, ln in enumerate(lines):
        y = origin[1] + i * step
        if shadow:
            cv2.putText(canvas, ln, (origin[0], y),
                        cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(canvas, ln, (origin[0], y),
                    cv2.FONT_HERSHEY_SIMPLEX, scale, color, 1, cv2.LINE_AA)


def render_4panel(
    gt_label: str,
    seed: int,
    rvec_gt: np.ndarray, tvec_gt: np.ndarray, theta1_gt: float, theta2_gt: float,
    obs: Dict, sol: Dict, errors: Dict, K: np.ndarray,
) -> np.ndarray:
    """1920×1080 4-panel grid (2x2)."""
    canvas = np.zeros((IMG_H, IMG_W, 3), dtype=np.uint8)

    # ---- 准备 GT 投影边 + 解算投影边 (在原图分辨率, 再降采到 panel) ----
    # 先画在全分辨率 canvas 上, 再 cv2.resize 到 panel 大小, 拼到 4 个角.
    def _make_full(rvec, tvec, theta1, theta2, edges_color):
        full = np.zeros((IMG_H, IMG_W, 3), dtype=np.uint8)
        edges_3d, vis_e = _visible_edges(rvec, theta1, theta2)
        _draw_edges(full, edges_3d, vis_e, rvec, tvec, K, edges_color, thickness=1)
        return full

    # GT canvas
    panel_gt_full = _make_full(rvec_gt, tvec_gt, theta1_gt, theta2_gt, (140, 140, 140))
    # cube_bbox 边框
    x, y, w, h = obs['cube_bbox']
    cv2.rectangle(panel_gt_full, (x, y), (x + w, y + h), (255, 200, 0), 2)
    # GT 中心 / 角 (真值, 绿/青)
    _draw_keypoints(panel_gt_full, obs['centers_2d_gt'], (0, 220, 0), radius=10, marker='circle')
    _draw_keypoints(panel_gt_full, obs['corners_2d_gt'], (220, 220, 0), radius=10, marker='x')
    # 模拟 YOLO 观测 (红中心 / 橙角)
    _draw_keypoints(panel_gt_full, obs['yolo_centers'], (0, 80, 255), radius=6, marker='circle')
    _draw_keypoints(panel_gt_full, obs['yolo_corners'], (0, 165, 255), radius=6, marker='x')
    # 模拟 Hough
    _draw_hough(panel_gt_full, obs['hough_segs'], (90, 90, 90), 1)

    # Solved canvas (white edges)
    if sol['rvec'] is not None:
        panel_sol_full = _make_full(sol['rvec'], sol['tvec'], sol['theta1_deg'], sol['theta2_deg'],
                                    (220, 220, 220))
        # 解算后投影 keypoint
        vis_c_s = _visible_centers(sol['rvec'])
        if vis_c_s.size:
            sol_c, _ = cv2.projectPoints(CENTERS_3D[vis_c_s], sol['rvec'], sol['tvec'], K, None)
            _draw_keypoints(panel_sol_full, sol_c.reshape(-1, 2), (0, 220, 0), radius=10, marker='circle')
        vis_v_s = _visible_corners(sol['rvec'])
        if vis_v_s.size:
            cm = get_dynamic_corners('z', sol['theta1_deg'], sol['theta2_deg'])
            sol_v, _ = cv2.projectPoints(cm[vis_v_s], sol['rvec'], sol['tvec'], K, None)
            _draw_keypoints(panel_sol_full, sol_v.reshape(-1, 2), (220, 220, 0), radius=10, marker='x')
        _draw_keypoints(panel_sol_full, obs['yolo_centers'], (0, 80, 255), radius=6, marker='circle')
        _draw_keypoints(panel_sol_full, obs['yolo_corners'], (0, 165, 255), radius=6, marker='x')
        _draw_hough(panel_sol_full, obs['hough_segs'], (90, 90, 90), 1)
    else:
        panel_sol_full = np.zeros_like(panel_gt_full)
        _put_lines(panel_sol_full, ['(no solution)'], origin=(40, 60), color=(0, 0, 255), scale=1.5)

    # Overlay panel: GT (faint gray) + Solved (cyan), 同 YOLO obs
    panel_overlay_full = np.zeros((IMG_H, IMG_W, 3), dtype=np.uint8)
    edges_3d_gt, vis_e_gt = _visible_edges(rvec_gt, theta1_gt, theta2_gt)
    _draw_edges(panel_overlay_full, edges_3d_gt, vis_e_gt, rvec_gt, tvec_gt, K, (100, 100, 100), thickness=1)
    if sol['rvec'] is not None:
        edges_3d_s, vis_e_s = _visible_edges(sol['rvec'], sol['theta1_deg'], sol['theta2_deg'])
        _draw_edges(panel_overlay_full, edges_3d_s, vis_e_s, sol['rvec'], sol['tvec'], K, (255, 220, 0), thickness=1)
    # 残差矢量 (yolo obs → 最近 model proj)
    if sol['rvec'] is not None and obs['centers_2d_gt'].size:
        sol_c_vis = _visible_centers(sol['rvec'])
        if sol_c_vis.size:
            sol_c, _ = cv2.projectPoints(CENTERS_3D[sol_c_vis], sol['rvec'], sol['tvec'], K, None)
            sol_c = sol_c.reshape(-1, 2)
            for y_obs in obs['yolo_centers']:
                d = np.linalg.norm(sol_c - y_obs, axis=1)
                m = sol_c[d.argmin()]
                cv2.line(panel_overlay_full,
                         (int(y_obs[0]), int(y_obs[1])),
                         (int(m[0]), int(m[1])),
                         (0, 100, 255), 1, cv2.LINE_AA)

    # 缩到 panel 大小 + 拼接
    def _to_panel(full: np.ndarray) -> np.ndarray:
        return cv2.resize(full, (PANEL_W, PANEL_H), interpolation=cv2.INTER_AREA)

    p_tl = _to_panel(panel_gt_full)
    p_tr = _to_panel(panel_sol_full)
    p_bl = _to_panel(panel_overlay_full)

    # HUD panel
    p_br = np.zeros((PANEL_H, PANEL_W, 3), dtype=np.uint8)
    pass_flag = errors['pass']
    pass_color = (0, 220, 0) if pass_flag else (0, 60, 255)
    hud_lines = [
        f"{gt_label}  seed={seed}",
        f"PASS={pass_flag}",
        "",
        "GT params:",
        f"  rvec = ({rvec_gt[0,0]:+.3f}, {rvec_gt[1,0]:+.3f}, {rvec_gt[2,0]:+.3f}) rad",
        f"  tvec = ({tvec_gt[0,0]:+.2f}, {tvec_gt[1,0]:+.2f}, {tvec_gt[2,0]:+.2f})",
        f"  theta = ({theta1_gt:+.2f}, {theta2_gt:+.2f}) deg",
        "",
        "Solved:",
    ]
    if sol['rvec'] is not None:
        hud_lines += [
            f"  rvec = ({sol['rvec'][0,0]:+.3f}, {sol['rvec'][1,0]:+.3f}, {sol['rvec'][2,0]:+.3f}) rad",
            f"  tvec = ({sol['tvec'][0,0]:+.2f}, {sol['tvec'][1,0]:+.2f}, {sol['tvec'][2,0]:+.2f})",
            f"  theta = ({sol['theta1_deg']:+.2f}, {sol['theta2_deg']:+.2f}) deg",
        ]
    else:
        hud_lines += ["  (no solution)"]
    hud_lines += [
        "",
        "Errors:",
        f"  rvec_err = {errors['rvec_err_deg']:.2f} deg  (thr 5.0)",
        f"  tvec_err = {errors['tvec_err_pct']*100:.2f} %    (thr 5.0)",
        f"  theta_err = {errors['theta_err_deg']:.2f} deg  (thr 2.0)",
        "",
        f"obs:  centers={len(obs['yolo_centers'])}/6,  corners={len(obs['yolo_corners'])}/8,  hough={len(obs['hough_segs'])}",
        f"cost:  center={sol['cost_center']:.1f}  corner={sol['cost_corner']:.1f}  edge={sol['cost_edge']:.1f}",
        f"total cost = {sol['cost']:.1f}",
    ]
    _put_lines(p_br, hud_lines, origin=(20, 30), step=24, color=(230, 230, 230), scale=0.55)
    # PASS/FAIL 大字
    cv2.putText(p_br, "PASS" if pass_flag else "FAIL",
                (PANEL_W - 180, 60), cv2.FONT_HERSHEY_SIMPLEX, 1.8, pass_color, 4, cv2.LINE_AA)

    # 拼装
    canvas[0:PANEL_H, 0:PANEL_W] = p_tl
    canvas[0:PANEL_H, PANEL_W:IMG_W] = p_tr
    canvas[PANEL_H:IMG_H, 0:PANEL_W] = p_bl
    canvas[PANEL_H:IMG_H, PANEL_W:IMG_W] = p_br
    # 面板分隔线
    cv2.line(canvas, (PANEL_W, 0), (PANEL_W, IMG_H), (60, 60, 60), 2)
    cv2.line(canvas, (0, PANEL_H), (IMG_W, PANEL_H), (60, 60, 60), 2)
    # Panel 标题
    _put_lines(canvas, ['(1) GT proj + sim obs'], origin=(20, 30), step=0, color=(255, 255, 255), scale=0.7)
    _put_lines(canvas, ['(2) Solved proj + sim obs'], origin=(PANEL_W + 20, 30), step=0, color=(255, 255, 255), scale=0.7)
    _put_lines(canvas, ['(3) GT(gray) vs Solved(yellow)'], origin=(20, PANEL_H + 30), step=0, color=(255, 255, 255), scale=0.7)
    return canvas


# ---------------------------------------------------------------------------
# 主流程
# ---------------------------------------------------------------------------

def _build_iso_rvec() -> np.ndarray:
    Rx, _ = cv2.Rodrigues(np.array([math.radians(-55.0), 0, 0]))
    Ry, _ = cv2.Rodrigues(np.array([0, math.radians(-30.0), 0]))
    R_iso = Rx @ Ry
    rvec_iso, _ = cv2.Rodrigues(R_iso)
    return rvec_iso.reshape(3, 1)


def build_gt_presets() -> List[Tuple]:
    rvec_iso = _build_iso_rvec()
    Rx45, _ = cv2.Rodrigues(np.array([math.radians(45), 0, 0]))
    rvec_x45, _ = cv2.Rodrigues(Rx45)
    Rx_n50, _ = cv2.Rodrigues(np.array([math.radians(-50), 0, 0]))
    Ry_20, _ = cv2.Rodrigues(np.array([0, math.radians(20), 0]))
    rvec_off, _ = cv2.Rodrigues(Rx_n50 @ Ry_20)
    Rx_n65, _ = cv2.Rodrigues(np.array([math.radians(-65), 0, 0]))
    Rz_15, _ = cv2.Rodrigues(np.array([0, 0, math.radians(15)]))
    rvec_close, _ = cv2.Rodrigues(Rx_n65 @ Rz_15)
    Rx_n40, _ = cv2.Rodrigues(np.array([math.radians(-40), 0, 0]))
    Ry_n25, _ = cv2.Rodrigues(np.array([0, math.radians(-25), 0]))
    Rz_n5, _ = cv2.Rodrigues(np.array([0, 0, math.radians(-5)]))
    rvec_far, _ = cv2.Rodrigues(Rx_n40 @ Ry_n25 @ Rz_n5)

    return [
        ('00_top_down',      np.zeros((3, 1)),                  np.array([[ 0.0], [ 0.0], [15.0]]),   0.0,   0.0),
        ('01_tilt_x_45',     rvec_x45.reshape(3, 1),            np.array([[ 0.0], [ 0.0], [15.0]]),   0.0,   0.0),
        ('02_iso',           rvec_iso,                          np.array([[ 0.0], [ 0.0], [15.0]]),   0.0,   0.0),
        ('03_iso_U22',       rvec_iso,                          np.array([[ 0.0], [ 0.0], [15.0]]),  22.0,   0.0),
        ('04_iso_U22_Dm15',  rvec_iso,                          np.array([[ 0.0], [ 0.0], [15.0]]),  22.0, -15.0),
        ('05_off_center',    rvec_off.reshape(3, 1),            np.array([[ 1.5], [-1.0], [12.0]]), -10.0,   0.0),
        ('06_close_skew',    rvec_close.reshape(3, 1),          np.array([[ 0.0], [ 0.0], [10.0]]),  30.0,  10.0),
        ('07_far_topcorner', rvec_far.reshape(3, 1),            np.array([[-1.0], [ 1.0], [20.0]]), -25.0,  22.0),
    ]


PASS_RVEC_DEG = 5.0
PASS_TVEC_PCT = 0.05
PASS_THETA_DEG = 2.0


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    K = camera_matrix(IMG_W, IMG_H)
    presets = build_gt_presets()
    seeds = [0, 1, 2]

    results = []
    print("=" * 110)
    print(f"{'GT preset':<22} {'seed':<5} {'rvec_e (deg)':<14} {'tvec_e (%)':<13} "
          f"{'theta_e (deg)':<14} {'cost':<12} pass")
    print("-" * 110)

    for label, rvec_gt, tvec_gt, t1_gt, t2_gt in presets:
        for seed in seeds:
            obs = simulate_observations(rvec_gt, tvec_gt, t1_gt, t2_gt, K, seed)
            try:
                sol = solve_pose_v1(
                    obs['yolo_centers'], obs['yolo_corners'],
                    obs['hough_segs'], obs['hough_buckets'],
                    obs['cube_bbox'], K,
                    n_candidates=200, top_k=12,
                    w_center=0.5,
                )
            except Exception as e:
                print(f"[{label}] seed={seed} solver crashed: {e}")
                sol = {'rvec': None, 'tvec': None, 'theta1_deg': None, 'theta2_deg': None,
                       'cost': float('inf'), 'cost_center': float('inf'),
                       'cost_corner': float('inf'), 'cost_edge': float('inf')}

            if sol['rvec'] is None:
                err = {'rvec_err_deg': float('inf'), 'tvec_err_pct': float('inf'),
                       'theta_err_deg': float('inf'), 'pass': False, 'sym_idx': -1}
            else:
                rvec_err_raw = rvec_angular_error_deg(sol['rvec'], rvec_gt)
                rvec_err_sym, sym_idx = rvec_error_mod_symmetry(sol['rvec'], rvec_gt)
                tvec_err = tvec_pct_error(sol['tvec'], tvec_gt)
                theta_err_sym = theta_error_mod_symmetry(
                    sol['theta1_deg'], sol['theta2_deg'], t1_gt, t2_gt)
                err = {
                    'rvec_err_deg': rvec_err_sym,
                    'rvec_err_raw_deg': rvec_err_raw,
                    'tvec_err_pct': tvec_err,
                    'theta_err_deg': theta_err_sym,
                    'sym_idx': sym_idx,
                    'pass': (rvec_err_sym < PASS_RVEC_DEG and
                             tvec_err < PASS_TVEC_PCT and
                             theta_err_sym < PASS_THETA_DEG),
                }
            results.append((label, seed, err, sol))

            print(f"{label:<22} {seed:<5} {err['rvec_err_deg']:<14.3f} "
                  f"{err['tvec_err_pct']*100:<13.3f} {err['theta_err_deg']:<14.3f} "
                  f"{sol['cost']:<12.2f} {'PASS' if err['pass'] else 'FAIL'}")

            # 渲染 4-panel
            canvas = render_4panel(label, seed, rvec_gt, tvec_gt, t1_gt, t2_gt,
                                   obs, sol, err, K)
            out_path = OUT_DIR / f"pose_sim_{label}_seed{seed}.png"
            cv2.imwrite(str(out_path), canvas)

    n_pass = sum(1 for _, _, e, _ in results if e['pass'])
    n_total = len(results)
    print("=" * 110)
    print(f"Pass rate: {n_pass}/{n_total} = {n_pass/n_total*100:.1f}%   (target ≥ 90%)")
    if n_pass / n_total < 0.9:
        print("FAILURE: pass rate below 90%")
        sys.exit(1)
    else:
        print("OK: closed-loop simulation passed.")


if __name__ == '__main__':
    main()
