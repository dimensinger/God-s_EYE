"""Step 1+2 验证: 白模 3D → 2D 前向投影, 含每 facelet 边集与遮挡剔除.

5 个预设 (rvec, tvec, axis, θ₁, θ₂):
    0. 朝下俯视:   仅 D(黄) 朝镜头
    1. X 轴 45° 倾: D + R + F 同时可见
    2. 等距斜视:   3 面均可见, axis='z' θ=0
    3. 等距斜视 + U 层转 22° (axis='z', θ₁=22, θ₂=0)
    4. 等距斜视 + U/D 同步转 22° (axis='z', θ₁=22, θ₂=22)

每张 1920×1080 黑底画布:
    - 通过 `model_edges_3d` 取 54 facelet × 4 边 = 216 条边段
    - 通过 `facelet_outward_normals_with_morphology` 取每边所属 facelet 法向
    - 用 (R @ n)[2] < 0 做遮挡剔除, 仅渲染朝镜头的边
    - 每边按所属面着色 (W/Y/G/B/O/R), 外棱用 1.5px 加粗 (端点都接触 cube outer)
    - 顶层 (U layer) 与底层 (D layer) 内边略加亮, 视觉区分
    - 8 角 X 标记 + 6 中心点标签 叠加在最上层

输出: projection_<n>_<label>.png 到本目录.

运行:
    conda activate cube_visualization
    python test/module_c_pose/development/solver_lab/test_forward_projection.py
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(PROJECT_ROOT))

from core.shared import (
    CENTERS_3D,
    CORNER_NAMES,
    FACE_ID_TO_LETTER,
    HALF,
    camera_matrix,
    facelet_outward_normals_with_morphology,
    get_dynamic_corners,
    model_edges_3d,
    visible_faces,
)


OUT_DIR = Path(__file__).resolve().parent
IMG_W, IMG_H = 1920, 1080

# 每个 facelet 的 face 字母 → 渲染颜色 (BGR). 与 _CENTER_BGR 一致, 但用于边线渲染.
FACE_BGR = {
    'U': (255, 255, 255),   # White
    'D': ( 50, 240, 240),   # Yellow (略压一点防眩光)
    'F': ( 60, 200,  60),   # Green
    'B': (200,  90,  60),   # Blue (偏暗, 黑底上不刺眼)
    'L': ( 50, 165, 240),   # Orange
    'R': ( 80,  80, 255),   # Red
}

# 6 中心点颜色 (BGR), 用于中心标签
CENTER_BGR = {
    'W': (255, 255, 255),
    'Y': (  0, 255, 255),
    'G': (  0, 200,   0),
    'B': (255,   0,   0),
    'O': (  0, 165, 255),
    'R': (  0,   0, 255),
}

# 物理面字母 → facelet 索引段 (用于判定边所属 face_letter)
def _facelet_letter(idx: int) -> str:
    if   idx <  9: return 'U'
    elif idx < 18: return 'R'
    elif idx < 27: return 'F'
    elif idx < 36: return 'D'
    elif idx < 45: return 'L'
    else:          return 'B'


# ---------------------------------------------------------------------------
# 投影 + 渲染
# ---------------------------------------------------------------------------

def project(pts_3d: np.ndarray, rvec: np.ndarray, tvec: np.ndarray, K: np.ndarray) -> np.ndarray:
    pts_2d, _ = cv2.projectPoints(pts_3d.astype(np.float64).reshape(-1, 3), rvec, tvec, K, None)
    return pts_2d.reshape(-1, 2)


def draw_marker_x(img, pt, color, size=10, thickness=2):
    x, y = int(round(pt[0])), int(round(pt[1]))
    cv2.line(img, (x - size, y - size), (x + size, y + size), color, thickness)
    cv2.line(img, (x - size, y + size), (x + size, y - size), color, thickness)


def is_outer_edge(P1_3d: np.ndarray, P2_3d: np.ndarray, eps: float = 1e-6) -> bool:
    """边是否贴在魔方外表面外棱上 (两端点同时到 ±HALF 平面). 经验性区分加粗用."""
    for ax in range(3):
        if abs(abs(P1_3d[ax]) - HALF) < eps and abs(abs(P2_3d[ax]) - HALF) < eps:
            return True
    return False


def cull_and_project_edges(
    edges_3d: np.ndarray,
    normals_3d: np.ndarray,
    rvec: np.ndarray,
    tvec: np.ndarray,
    K: np.ndarray,
):
    """遮挡剔除 + 投影. 返回:
        kept_idx:  (M,) 留下的边在原 216 列表中的索引
        proj:      (M, 2, 2) 投影后的 2D 端点对
        normals_cam_z:  (M,) 每条边 facelet normal 旋转到相机系的 z 分量 (越负越正面朝向)
    """
    R_mat, _ = cv2.Rodrigues(rvec)
    # (216, 3) → 旋转到相机系, 取 z
    n_cam = normals_3d @ R_mat.T
    n_z = n_cam[:, 2]
    # < 0 => face outward toward camera => visible
    mask = n_z < -1e-3
    kept_idx = np.where(mask)[0]
    if kept_idx.size == 0:
        return kept_idx, np.empty((0, 2, 2)), np.empty((0,))

    # 端点拼到一起一次性投影, 减少 cv2 调用开销
    pts = edges_3d[kept_idx].reshape(-1, 3)  # (M*2, 3)
    pts_2d = project(pts, rvec, tvec, K)     # (M*2, 2)
    proj = pts_2d.reshape(-1, 2, 2)          # (M, 2, 2)
    return kept_idx, proj, n_z[kept_idx]


def draw_pose(canvas, rvec, tvec, axis, t1_deg, t2_deg, K, label):
    """渲染单张: facelet 边集 (含遮挡) + 8 角 X 标 + 6 中心点."""
    # === 1. facelet 边集 + 遮挡剔除 + 投影 ===
    edges_3d, normals_3d = model_edges_3d(axis, t1_deg, t2_deg)
    kept_idx, edges_2d, n_z = cull_and_project_edges(edges_3d, normals_3d, rvec, tvec, K)

    # 渲染顺序: 先里层 (n_z 接近 0 = 斜视) 后正面 (n_z 接近 -1), 使正面边覆盖斜视边
    # n_z 越小 (越负) 越正对镜头. argsort 升序 = 先画 -1 最正面的, 再画接近 0 的
    # 我们想要"接近 0 的先画, 正对镜头的后画 (盖在上面)", 所以 argsort(-n_z) 升序 = n_z 从大到小
    order = np.argsort(-n_z)  # 从最不正面 (n_z 接近 0) 排到最正面 (n_z 接近 -1)
    for o in order:
        i = kept_idx[o]
        # facelet idx = i // 4
        face_letter = _facelet_letter(int(i // 4))
        col = FACE_BGR[face_letter]
        P1 = edges_3d[i, 0]
        P2 = edges_3d[i, 1]
        p1 = edges_2d[o, 0]
        p2 = edges_2d[o, 1]
        thick = 3 if is_outer_edge(P1, P2) else 1
        cv2.line(canvas,
                 (int(round(p1[0])), int(round(p1[1]))),
                 (int(round(p2[0])), int(round(p2[1]))),
                 col, thick, cv2.LINE_AA)

    # === 2. 8 角动态位置 (上层叠加 X 标) ===
    corners_3d = get_dynamic_corners(axis, t1_deg, t2_deg)
    corners_2d = project(corners_3d, rvec, tvec, K)

    # === 3. 6 中心 (中心点 + 字母) ===
    centers_2d = project(CENTERS_3D, rvec, tvec, K)

    # 角点 X 标: 顶层暖色, 底层冷色
    for name, pt2d in zip(CORNER_NAMES, corners_2d):
        c = (60, 200, 255) if name.endswith('_W') else (255, 180, 100)
        draw_marker_x(canvas, pt2d, c, size=11, thickness=2)
        cv2.putText(canvas, name,
                    (int(pt2d[0]) + 10, int(pt2d[1]) - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, c, 1, cv2.LINE_AA)

    # 中心点 dot + 颜色字母
    for fid, pt2d in enumerate(centers_2d):
        letter = FACE_ID_TO_LETTER[fid]
        col = CENTER_BGR[letter]
        cv2.circle(canvas, (int(pt2d[0]), int(pt2d[1])), 8, (0, 0, 0), -1)
        cv2.circle(canvas, (int(pt2d[0]), int(pt2d[1])), 6, col, -1)
        cv2.putText(canvas, letter,
                    (int(pt2d[0]) + 14, int(pt2d[1]) + 6),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, col, 2, cv2.LINE_AA)

    # === 4. HUD ===
    vf = visible_faces(rvec)
    n_visible_edges = len(kept_idx)
    lines = [
        f"#{label}",
        f"rvec = ({rvec[0,0]:+.2f}, {rvec[1,0]:+.2f}, {rvec[2,0]:+.2f}) rad",
        f"tvec = ({tvec[0,0]:+.1f}, {tvec[1,0]:+.1f}, {tvec[2,0]:+.1f})",
        f"axis = '{axis}'  theta1 = {t1_deg:.1f}deg  theta2 = {t2_deg:.1f}deg",
        f"visible faces (3D model side) = {sorted(vf)}",
        f"visible edges = {n_visible_edges} / 216  (occlusion culled)",
    ]
    for i, ln in enumerate(lines):
        y = 30 + i * 30
        cv2.putText(canvas, ln, (20, y), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 4, cv2.LINE_AA)
        cv2.putText(canvas, ln, (20, y), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (240, 240, 240), 1, cv2.LINE_AA)

    return corners_2d, centers_2d, n_visible_edges


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    K = camera_matrix(IMG_W, IMG_H)

    # 等距斜视 rvec: 让 W/D/某些侧面可见. 用 Rx(-55) @ Ry(-30) 组合.
    Rx, _ = cv2.Rodrigues(np.array([math.radians(-55.0), 0, 0]))
    Ry, _ = cv2.Rodrigues(np.array([0, math.radians(-30.0), 0]))
    R_iso = Rx @ Ry
    rvec_iso, _ = cv2.Rodrigues(R_iso)

    presets = [
        ('00_identity_top_down', np.zeros((3, 1)),                              np.array([[0.0], [0.0], [15.0]]), 'z',  0.0,  0.0),
        ('01_tilt_x_45',         np.array([[math.radians(45)], [0], [0]]),       np.array([[0.0], [0.0], [15.0]]), 'z',  0.0,  0.0),
        ('02_isometric_3faces',  rvec_iso,                                       np.array([[0.0], [0.0], [15.0]]), 'z',  0.0,  0.0),
        ('03_iso_U_22deg',       rvec_iso,                                       np.array([[0.0], [0.0], [15.0]]), 'z', 22.0,  0.0),
        ('04_iso_U_D_22deg',     rvec_iso,                                       np.array([[0.0], [0.0], [15.0]]), 'z', 22.0, 22.0),
    ]

    for label, rvec, tvec, axis, t1, t2 in presets:
        canvas = np.zeros((IMG_H, IMG_W, 3), dtype=np.uint8)
        corners_2d, centers_2d, n_vis = draw_pose(canvas, rvec, tvec, axis, t1, t2, K, label)
        out_path = OUT_DIR / f"projection_{label}.png"
        cv2.imwrite(str(out_path), canvas)
        print(f"[{label}]  visible_edges = {n_vis:3d}  -> {out_path.name}")
        with np.printoptions(precision=1, suppress=True):
            print("    corners_2d =")
            for name, pt in zip(CORNER_NAMES, corners_2d):
                print(f"      {name:>7}: {pt}")
            print("    centers_2d =")
            for fid in range(6):
                letter = FACE_ID_TO_LETTER[fid]
                print(f"      {letter}: {centers_2d[fid]}")

    print("\n=== Step 1+2 forward projection done ===")
    print(f"5 PNGs written to {OUT_DIR}")


if __name__ == "__main__":
    main()
