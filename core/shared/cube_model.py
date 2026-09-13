"""魔方白模 3D 几何工具.

从 `CubingVisualization/vision/geometry.py` 与 `engine/cube_state.py` 迁移而来,
解耦了原本对 `CubeStateEngine` 的依赖 (calculate_keypoints 内联成纯函数).
本模块只关心 "几何 / 投影 / 形态学", 不涉及位板 / 颜色, 这些归 Module D.

坐标系约定 (与上游 CubingVisualization 一致):
    +Z = White (U 顶)
    -Z = Yellow (D)
    +Y = Red   (R)
    -Y = Orange(L)
    +X = Green (F)
    -X = Blue  (B)
半边长 = 1.5 (单棋格棱长 = 1).

主要导出:
    常量:
        CENTERS_3D       (6, 3)  6 个面中心 (与 calculate_keypoints 顺序一致)
        CORNERS_3D_BASE  (8, 3)  8 个角基础位置 (θ₁=θ₂=0)
        FACE_NORMALS     dict    6 面外法向
        LAYER_FACELETS   dict    每层包含的 facelet 索引 (含相邻侧面 row)
        AXIS_MAP         dict    旋转轴假设 → (layer1_name, layer2_name)
        BASE_POSITIONS   (54, 3) 静态 facelet 中心
        BASE_UV_AXES     (54, 2, 3) 静态 facelet 局部 u/v 轴

    函数:
        rotate_x/_y/_z(pts, alpha_rad)
        camera_matrix(W, H, focal_mm=50, sensor_h_mm=24)
        calculate_keypoints(axis, θ₁_deg, θ₂_deg)         # 含层旋转的 6 中心 + 8 角
        get_dynamic_corners(axis, θ₁_deg, θ₂_deg)         # 上述 8 角, 顺序与 CORNERS_3D_BASE 一致
        facelet_positions_with_morphology(axis, θ₁, θ₂)
        facelet_uv_axes_with_morphology(axis, θ₁, θ₂)
        get_facelet_polygon_3d(center, u, v)
        project_facelet_polygon(center, u, v, rvec, tvec, K)
        visible_faces(rvec)
        model_edges_3d(axis, θ₁, θ₂)                      # Step 2 实现, 现为 NotImplementedError
"""

from __future__ import annotations

import math
from typing import Dict, List, Set, Tuple

import cv2
import numpy as np


# ---------------------------------------------------------------------------
# 3D 几何常量
# ---------------------------------------------------------------------------

HALF: float = 1.5  # 魔方半边长 (单棋格棱长 = 1, 整体棱长 3)

# 6 个面中心 3D 坐标. 顺序: W, Y, G, B, O, R (与 coarse_pose_p3p 的 face_id 一致)
CENTERS_3D: np.ndarray = np.array([
    [ 0.0,   0.0,  HALF],   # 0 = W  White center (+Z, U 顶)
    [ 0.0,   0.0, -HALF],   # 1 = Y  Yellow center (-Z, D 底)
    [ HALF,  0.0,  0.0 ],   # 2 = G  Green center (+X, F 前)
    [-HALF,  0.0,  0.0 ],   # 3 = B  Blue center (-X, B 后)
    [ 0.0,  -HALF, 0.0 ],   # 4 = O  Orange center (-Y, L 左)
    [ 0.0,   HALF, 0.0 ],   # 5 = R  Red center (+Y, R 右)
], dtype=np.float64)

# 6 个面中心的 face_id ↔ 颜色字母 双向映射 (与 CENTERS_3D 一致)
FACE_ID_TO_LETTER: Dict[int, str] = {0: 'W', 1: 'Y', 2: 'G', 3: 'B', 4: 'O', 5: 'R'}
LETTER_TO_FACE_ID: Dict[str, int] = {v: k for k, v in FACE_ID_TO_LETTER.items()}

# 8 个角基础位置 (θ₁ = θ₂ = 0). 顺序按 (X 符号, Y 符号, Z 符号) 笛卡尔积:
# 命名: <X-color>_<Y-color>_<Z-color>, 其中 X∈{G,B}, Y∈{R,O}, Z∈{W,Y}
CORNERS_3D_BASE: np.ndarray = np.array([
    [-HALF, -HALF,  HALF],   # 0  B_O_W
    [-HALF,  HALF,  HALF],   # 1  B_R_W
    [ HALF, -HALF,  HALF],   # 2  G_O_W
    [ HALF,  HALF,  HALF],   # 3  G_R_W
    [-HALF, -HALF, -HALF],   # 4  B_O_Y
    [-HALF,  HALF, -HALF],   # 5  B_R_Y
    [ HALF, -HALF, -HALF],   # 6  G_O_Y
    [ HALF,  HALF, -HALF],   # 7  G_R_Y
], dtype=np.float64)

# CORNERS_3D_BASE 第 i 行对应的角名 (供 get_dynamic_corners 反查 calculate_keypoints 输出)
CORNER_NAMES: List[str] = [
    'B_O_W', 'B_R_W', 'G_O_W', 'G_R_W',
    'B_O_Y', 'B_R_Y', 'G_O_Y', 'G_R_Y',
]

# 6 面外法向 (模型空间, 单位向量)
FACE_NORMALS: Dict[str, np.ndarray] = {
    'U': np.array([0.0,  0.0,  1.0]),   # White  +Z
    'D': np.array([0.0,  0.0, -1.0]),   # Yellow -Z
    'F': np.array([1.0,  0.0,  0.0]),   # Green  +X
    'B': np.array([-1.0, 0.0,  0.0]),   # Blue   -X
    'R': np.array([0.0,  1.0,  0.0]),   # Red    +Y
    'L': np.array([0.0, -1.0,  0.0]),   # Orange -Y
}

# 每层包含的 54 facelet 索引 (含相邻侧面 row).
# 由 BASE_POSITIONS 3D 坐标动态计算: 坐标轴正向 > 0.5 → layer1, 负向 < -0.5 → layer2.
def _build_layer_facelets(axis: str) -> Tuple[List[int], List[int]]:
    """返回 (layer1_facelets, layer2_facelets), 基于 3D 坐标动态判定层归属."""
    layer1, layer2 = AXIS_MAP[axis]
    axis_idx = {'x': 0, 'y': 1, 'z': 2}[axis]
    coords = BASE_POSITIONS[:, axis_idx]
    idx1 = [int(i) for i in np.where(coords > 0.5)[0]]
    idx2 = [int(i) for i in np.where(coords < -0.5)[0]]
    return idx1, idx2

# 旋转轴假设 → (正向面 layer, 反向面 layer). 上游 _AXIS_MAP 的轴 ID 段被丢弃 (无引用).
AXIS_MAP: Dict[str, Tuple[str, str]] = {
    'z': ('U', 'D'),   # 顶 / 底层绕 Z 轴 (theta1 用 U, theta2 用 D)
    'y': ('R', 'L'),   # 右 / 左层绕 Y 轴
    'x': ('F', 'B'),   # 前 / 后层绕 X 轴
}

# ---------------------------------------------------------------------------
# 旋转工具 (3D 点云)
# ---------------------------------------------------------------------------

def rotate_x(pts: np.ndarray, alpha_rad: float) -> np.ndarray:
    """绕 X 轴旋转 (N,3) 点云: Y'=Y cos - Z sin, Z'=Y sin + Z cos."""
    c, s = math.cos(alpha_rad), math.sin(alpha_rad)
    out = pts.copy()
    out[:, 1] = pts[:, 1] * c - pts[:, 2] * s
    out[:, 2] = pts[:, 1] * s + pts[:, 2] * c
    return out


def rotate_y(pts: np.ndarray, alpha_rad: float) -> np.ndarray:
    """绕 Y 轴旋转 (N,3) 点云: X'=X cos + Z sin, Z'=-X sin + Z cos."""
    c, s = math.cos(alpha_rad), math.sin(alpha_rad)
    out = pts.copy()
    out[:, 0] = pts[:, 0] * c + pts[:, 2] * s
    out[:, 2] = -pts[:, 0] * s + pts[:, 2] * c
    return out


def rotate_z(pts: np.ndarray, alpha_rad: float) -> np.ndarray:
    """绕 Z 轴旋转 (N,3) 点云: X'=X cos - Y sin, Y'=X sin + Y cos."""
    c, s = math.cos(alpha_rad), math.sin(alpha_rad)
    out = pts.copy()
    out[:, 0] = pts[:, 0] * c - pts[:, 1] * s
    out[:, 1] = pts[:, 0] * s + pts[:, 1] * c
    return out


_AXIS_TO_ROTATE = {'x': rotate_x, 'y': rotate_y, 'z': rotate_z}


# ---------------------------------------------------------------------------
# 相机内参
# ---------------------------------------------------------------------------

def camera_matrix(
    img_w: int,
    img_h: int,
    focal_mm: float = 50.0,
    sensor_h_mm: float = 24.0,
) -> np.ndarray:
    """Blender 默认全画幅相机内参 (50mm 镜头, 24mm 传感器高度).

    fy = img_h * (focal_mm / sensor_h_mm)
    fx = fy (方形像素)
    """
    fy = img_h * (focal_mm / sensor_h_mm)
    fx = fy
    cx = img_w / 2.0
    cy = img_h / 2.0
    return np.array([
        [fx, 0.0, cx],
        [0.0, fy, cy],
        [0.0, 0.0, 1.0],
    ], dtype=np.float64)


# ---------------------------------------------------------------------------
# 14 个关键点 (6 中心 + 8 角), 含旋转层形态学
# ---------------------------------------------------------------------------

def calculate_keypoints(
    axis: str,
    theta1_deg: float,
    theta2_deg: float,
) -> Dict[str, Dict[str, Tuple[float, float, float]]]:
    """计算魔方 14 个关键点的 3D 坐标 (6 中心 + 8 角), 含形态学层旋转.

    从 `engine.cube_state.CubeStateEngine.calculate_keypoints` 内联而来, 解耦
    CubeStateEngine 依赖. 与原版的差异: 只有此一个静态函数, 不引入位板逻辑.

    Args:
        axis: 旋转轴, 'x' (绿/蓝 = F/B 层) | 'y' (红/橙 = R/L 层) | 'z' (白/黄 = U/D 层).
        theta1_deg: 正方向面层旋转角 (顺时针为正), 范围 [-180, 180].
            axis='x' 时为绿色面 (F);  axis='y' 时为红色面 (R);  axis='z' 时为白色面 (U).
        theta2_deg: 反方向面层旋转角, 同上. 蓝 (B) / 橙 (L) / 黄 (D).

    Returns:
        {
            'centers':  {'G','B','R','O','W','Y' -> (x, y, z)},   # 6 中心, 静态
            'vertices': {'<Xcol>_<Ycol>_<Zcol>' -> (x, y, z)},     # 8 角, 含层旋转
        }

    Note:
        顺/逆时针约定: 正方向面层用 -theta_rad 旋转 (从轴正向看顺时针),
        反方向面层用 +theta_rad 旋转 (从轴负向看顺时针, 等价于绕原轴 -theta).
    """
    if axis not in ('x', 'y', 'z'):
        raise ValueError(f"axis must be 'x', 'y', or 'z', got {axis!r}")

    centers = {
        'G': ( HALF,  0.0,   0.0),
        'B': (-HALF,  0.0,   0.0),
        'R': ( 0.0,   HALF,  0.0),
        'O': ( 0.0,  -HALF,  0.0),
        'W': ( 0.0,   0.0,   HALF),
        'Y': ( 0.0,   0.0,  -HALF),
    }

    t1_rad = math.radians(theta1_deg)
    t2_rad = math.radians(theta2_deg)

    cos_t1, sin_t1 = math.cos(-t1_rad), math.sin(-t1_rad)   # 正向面: -theta
    cos_t2, sin_t2 = math.cos( t2_rad), math.sin( t2_rad)   # 反向面: +theta

    vertices: Dict[str, Tuple[float, float, float]] = {}

    if axis == 'x':
        # 绕 X: 影响 Y, Z. F (+X, G) 用 theta1, B (-X) 用 theta2.
        rot_map = {'G': (cos_t1, sin_t1), 'B': (cos_t2, sin_t2)}
        for sx, x_col in ((1, 'G'), (-1, 'B')):
            x = sx * HALF
            cos_t, sin_t = rot_map[x_col]
            for sy, y_col in ((1, 'R'), (-1, 'O')):
                for sz, z_col in ((1, 'W'), (-1, 'Y')):
                    y_raw = sy * HALF
                    z_raw = sz * HALF
                    y = y_raw * cos_t - z_raw * sin_t
                    z = y_raw * sin_t + z_raw * cos_t
                    vertices[f"{x_col}_{y_col}_{z_col}"] = (x, y, z)

    elif axis == 'y':
        # 绕 Y: 影响 X, Z. R (+Y) 用 theta1, L (-Y, O) 用 theta2.
        rot_map = {'R': (cos_t1, sin_t1), 'O': (cos_t2, sin_t2)}
        for sy, y_col in ((1, 'R'), (-1, 'O')):
            y = sy * HALF
            cos_t, sin_t = rot_map[y_col]
            for sx, x_col in ((1, 'G'), (-1, 'B')):
                for sz, z_col in ((1, 'W'), (-1, 'Y')):
                    x_raw = sx * HALF
                    z_raw = sz * HALF
                    x = x_raw * cos_t + z_raw * sin_t
                    z = -x_raw * sin_t + z_raw * cos_t
                    vertices[f"{x_col}_{y_col}_{z_col}"] = (x, y, z)

    else:  # axis == 'z'
        # 绕 Z: 影响 X, Y. U (+Z, W) 用 theta1, D (-Z, Y) 用 theta2.
        rot_map = {'W': (cos_t1, sin_t1), 'Y': (cos_t2, sin_t2)}
        for sz, z_col in ((1, 'W'), (-1, 'Y')):
            z = sz * HALF
            cos_t, sin_t = rot_map[z_col]
            for sx, x_col in ((1, 'G'), (-1, 'B')):
                for sy, y_col in ((1, 'R'), (-1, 'O')):
                    x_raw = sx * HALF
                    y_raw = sy * HALF
                    x = x_raw * cos_t - y_raw * sin_t
                    y = x_raw * sin_t + y_raw * cos_t
                    vertices[f"{x_col}_{y_col}_{z_col}"] = (x, y, z)

    return {'centers': centers, 'vertices': vertices}


def get_dynamic_corners(axis: str, theta1_deg: float, theta2_deg: float) -> np.ndarray:
    """返回 8 角动态位置, shape (8, 3), 顺序与 CORNERS_3D_BASE 一致.

    在 θ₁=θ₂=0 时, 输出应与 CORNERS_3D_BASE 完全一致 (用 np.allclose 验证).
    """
    res = calculate_keypoints(axis, theta1_deg, theta2_deg)
    verts = res['vertices']
    return np.array([verts[name] for name in CORNER_NAMES], dtype=np.float64)


# ---------------------------------------------------------------------------
# 54 facelet 中心 + 局部 u/v 轴 (静态, θ=0)
# ---------------------------------------------------------------------------

def _build_base_positions() -> np.ndarray:
    """54 个 facelet 中心 (模型空间, θ=0). 复现自 renderer.js calculateFaceletPosition()."""
    pos = np.zeros((54, 3), dtype=np.float64)

    def _rc(i: int, start: int) -> Tuple[int, int]:
        return (i - start) // 3, (i - start) % 3

    for i in range(9):                      # U (+Z, White)
        r, c = _rc(i, 0)
        pos[i] = [r - 1, c - 1, HALF]
    for i in range(9, 18):                  # R (+Y, Red)
        r, c = _rc(i, 9)
        pos[i] = [1 - c, HALF, 1 - r]
    for i in range(18, 27):                 # F (+X, Green)
        r, c = _rc(i, 18)
        pos[i] = [HALF, c - 1, 1 - r]
    for i in range(27, 36):                 # D (-Z, Yellow)
        r, c = _rc(i, 27)
        pos[i] = [r - 1, c - 1, -HALF]
    for i in range(36, 45):                 # L (-Y, Orange)
        r, c = _rc(i, 36)
        pos[i] = [c - 1, -HALF, 1 - r]
    for i in range(45, 54):                 # B (-X, Blue)
        r, c = _rc(i, 45)
        pos[i] = [-HALF, 1 - c, 1 - r]

    return pos


BASE_POSITIONS: np.ndarray = _build_base_positions()

# 预计算 LAYER_FACELETS: 基于 BASE_POSITIONS 3D 坐标动态判定层归属,
# 替代原 renderer.js 硬编码 (原 D 面 ring facelet 在 x 轴下 F/B 层分配有误).
_LAYER_FACELETS_CACHE: Dict[str, List[int]] = {}
for _ax in ('x', 'y', 'z'):
    _l1_name, _l2_name = AXIS_MAP[_ax]
    _l1, _l2 = _build_layer_facelets(_ax)
    _LAYER_FACELETS_CACHE[_l1_name] = _l1
    _LAYER_FACELETS_CACHE[_l2_name] = _l2
LAYER_FACELETS: Dict[str, List[int]] = _LAYER_FACELETS_CACHE


def compute_unreliable_layers(
    axis: str,
    rvec: np.ndarray,
    tvec: np.ndarray,
    K: np.ndarray,
    corners_2d: np.ndarray,
    corner_dist_thresh: float = 30.0,
) -> Set[str]:
    """返回角点覆盖为 0 的层名集合.

    对当前旋转轴, 将魔方视为三个独立层的堆叠:
      axis='z' → U / (middle) / D
      axis='x' → F / (middle) / B
      axis='y' → R / (middle) / L

    仅两端层可独立旋转 (由 θ₁/θ₂ 控制). 若某一端层的 4 个角在
    检测结果中全部缺失, 则说明该层的位置约束不足, 其面元颜色不可靠.

    Args:
        axis: 旋转轴 'x'|'y'|'z'.
        rvec: (3,1) 旋转向量.
        tvec: (3,1) 平移向量.
        K: (3,3) 相机内参.
        corners_2d: (M,2) 检测到的 2D 角点.
        corner_dist_thresh: 3D→2D 投影与检测角点的最大匹配距离 (px).

    Returns:
        不可靠层名集合, e.g. {'U'} 或 {'F','B'}.
    """
    if axis is None or rvec is None or tvec is None:
        return set()
    if corners_2d is None or len(corners_2d) == 0:
        return set(AXIS_MAP[axis])

    projected, _ = cv2.projectPoints(CORNERS_3D_BASE, rvec, tvec, K, None)
    projected = projected.reshape(-1, 2)
    detected = np.asarray(corners_2d, dtype=np.float64)

    unreliable: Set[str] = set()
    layer1, layer2 = AXIS_MAP[axis]
    axis_idx = {'x': 0, 'y': 1, 'z': 2}[axis]

    for layer_name in (layer1, layer2):
        sign = 1.0 if layer_name in ('U', 'F', 'R') else -1.0
        corner_mask = CORNERS_3D_BASE[:, axis_idx] * sign > 0

        has_corner = False
        for ci in np.where(corner_mask)[0]:
            min_dist = np.min(np.linalg.norm(detected - projected[ci], axis=1))
            if min_dist < corner_dist_thresh:
                has_corner = True
                break

        if not has_corner:
            unreliable.add(layer_name)

    return unreliable


def _build_base_uv_axes() -> np.ndarray:
    """54 facelet 局部 (u, v) = (row+, col+) 单位向量, shape (54, 2, 3).

    见 facelet_uv_axes_with_morphology() docstring 中的逐面推导.
    """
    uv = np.zeros((54, 2, 3), dtype=np.float64)
    # U (0-8):  pos = [r-1, c-1, 1.5]
    for i in range(9):
        uv[i, 0] = [1.0,  0.0,  0.0]
        uv[i, 1] = [0.0,  1.0,  0.0]
    # R (9-17): pos = [1-c, 1.5, 1-r]
    for i in range(9, 18):
        uv[i, 0] = [0.0,  0.0, -1.0]
        uv[i, 1] = [-1.0, 0.0,  0.0]
    # F (18-26): pos = [1.5, c-1, 1-r]
    for i in range(18, 27):
        uv[i, 0] = [0.0,  0.0, -1.0]
        uv[i, 1] = [0.0,  1.0,  0.0]
    # D (27-35): pos = [r-1, c-1, -1.5]
    for i in range(27, 36):
        uv[i, 0] = [1.0,  0.0,  0.0]
        uv[i, 1] = [0.0,  1.0,  0.0]
    # L (36-44): pos = [c-1, -1.5, 1-r]
    for i in range(36, 45):
        uv[i, 0] = [0.0,  0.0, -1.0]
        uv[i, 1] = [1.0,  0.0,  0.0]
    # B (45-53): pos = [-1.5, 1-c, 1-r]
    for i in range(45, 54):
        uv[i, 0] = [0.0,  0.0, -1.0]
        uv[i, 1] = [0.0, -1.0,  0.0]
    return uv


BASE_UV_AXES: np.ndarray = _build_base_uv_axes()


# ---------------------------------------------------------------------------
# 形态学旋转: facelet 中心 + u/v 轴
# ---------------------------------------------------------------------------

def _layer_index_arrays(axis: str) -> Tuple[np.ndarray, np.ndarray]:
    """返回 (idx1, idx2): 正向面层与反向面层的 facelet 索引数组."""
    layer1, layer2 = AXIS_MAP[axis]
    return (
        np.array(sorted(set(LAYER_FACELETS[layer1])), dtype=int),
        np.array(sorted(set(LAYER_FACELETS[layer2])), dtype=int),
    )


def facelet_positions_with_morphology(
    axis: str,
    theta1_deg: float,
    theta2_deg: float,
) -> np.ndarray:
    """54 facelet 中心 (含层旋转), shape (54, 3).

    与 calculate_keypoints 的角度约定一致:
        正向面层 (layer1) 旋转 -theta1_rad
        反向面层 (layer2) 旋转 +theta2_rad
    """
    rot_fn = _AXIS_TO_ROTATE[axis]
    t1_rad = math.radians(theta1_deg)
    t2_rad = math.radians(theta2_deg)
    idx1, idx2 = _layer_index_arrays(axis)

    positions = BASE_POSITIONS.copy()
    if idx1.size:
        positions[idx1] = rot_fn(positions[idx1], -t1_rad)
    if idx2.size:
        positions[idx2] = rot_fn(positions[idx2],  t2_rad)
    return positions


def facelet_uv_axes_with_morphology(
    axis: str,
    theta1_deg: float,
    theta2_deg: float,
) -> np.ndarray:
    """54 facelet 局部 (u, v) 轴 (含层旋转), shape (54, 2, 3).

    层旋转时不仅 facelet 中心移位, facelet 自身也"侧倾" — 局部 u/v 轴必须同步
    旋转, 这样投影出来的四边形跟着贴片走, 而不是停在 axis-aligned.
    """
    rot_fn = _AXIS_TO_ROTATE[axis]
    t1_rad = math.radians(theta1_deg)
    t2_rad = math.radians(theta2_deg)
    idx1, idx2 = _layer_index_arrays(axis)

    uv = BASE_UV_AXES.copy()
    if idx1.size:
        uv[idx1, 0] = rot_fn(uv[idx1, 0], -t1_rad)
        uv[idx1, 1] = rot_fn(uv[idx1, 1], -t1_rad)
    if idx2.size:
        uv[idx2, 0] = rot_fn(uv[idx2, 0],  t2_rad)
        uv[idx2, 1] = rot_fn(uv[idx2, 1],  t2_rad)
    return uv


# ---------------------------------------------------------------------------
# Facelet 多边形 (供 Module D 颜色采样, 含层倾斜)
# ---------------------------------------------------------------------------

# facelet 多边形半边长 (留 0.05 边距, 避免吸到贴片塑料缝)
_FACELET_HALF: float = 0.45


def get_facelet_polygon_3d(
    center_3d: np.ndarray,
    u_axis: np.ndarray,
    v_axis: np.ndarray,
) -> np.ndarray:
    """单 facelet 的 4 顶点 3D 坐标 (顺时针: +u+v, -u+v, -u-v, +u-v).

    half = 0.45, 防止 ROI 吸到塑料缝 / 圆角.
    """
    size = _FACELET_HALF
    pts = [
        center_3d + size * u_axis + size * v_axis,
        center_3d - size * u_axis + size * v_axis,
        center_3d - size * u_axis - size * v_axis,
        center_3d + size * u_axis - size * v_axis,
    ]
    return np.array(pts, dtype=np.float64)


def project_facelet_polygon(
    center_3d: np.ndarray,
    u_axis: np.ndarray,
    v_axis: np.ndarray,
    rvec: np.ndarray,
    tvec: np.ndarray,
    K: np.ndarray,
) -> np.ndarray:
    """投影单 facelet 的 4 顶点到 2D 像素坐标, shape (4, 2)."""
    pts_3d = get_facelet_polygon_3d(center_3d, u_axis, v_axis)
    pts_2d, _ = cv2.projectPoints(pts_3d, rvec, tvec, K, None)
    return pts_2d.reshape(4, 2)


# ---------------------------------------------------------------------------
# 可见面判定
# ---------------------------------------------------------------------------

def visible_faces(rvec: np.ndarray) -> Set[str]:
    """给定相机位姿, 返回 6 面中朝向相机的子集.

    OpenCV 相机系: +Z 指向画面里, 物体在相机前方即 z_cam > 0.
    一个面 "朝向相机" 当且仅当其外法向 (旋转到相机系后) 的 z 分量 < 0.
    """
    R_mat, _ = cv2.Rodrigues(rvec)
    visible = set()
    for face, n in FACE_NORMALS.items():
        if float((R_mat @ n)[2]) < 0.0:
            visible.add(face)
    return visible


# ---------------------------------------------------------------------------
# 模型边集 (Step 2 实现)
# ---------------------------------------------------------------------------

# Facelet 索引 → 所属面字母 (与 FACE_NORMALS 对齐). 用于按面查 outward normal.
FACELET_TO_FACE: Dict[int, str] = {}
for _i in range(0, 9):   FACELET_TO_FACE[_i] = 'U'
for _i in range(9, 18):  FACELET_TO_FACE[_i] = 'R'
for _i in range(18, 27): FACELET_TO_FACE[_i] = 'F'
for _i in range(27, 36): FACELET_TO_FACE[_i] = 'D'
for _i in range(36, 45): FACELET_TO_FACE[_i] = 'L'
for _i in range(45, 54): FACELET_TO_FACE[_i] = 'B'
del _i


def facelet_outward_normals_with_morphology(
    axis: str,
    theta1_deg: float,
    theta2_deg: float,
) -> np.ndarray:
    """54 个 facelet 的外向法向 (含形态学旋转), shape (54, 3).

    用途: 遮挡剔除 (occlusion culling). 即给定相机位姿 rvec, 一个 facelet 的
    投影边集只在 (R @ n)[2] < 0 时才需要画 / 计费.

    与 cross(u_axis, v_axis) 不同 — 后者在 D 面上方向反了 (uv 帧是左手, 跟外
    向 -Z 不对应). 这里走 face 字母 → FACE_NORMALS 查表的稳定路径.
    """
    rot_fn = _AXIS_TO_ROTATE[axis]
    t1_rad = math.radians(theta1_deg)
    t2_rad = math.radians(theta2_deg)
    idx1, idx2 = _layer_index_arrays(axis)

    normals = np.zeros((54, 3), dtype=np.float64)
    for i in range(54):
        normals[i] = FACE_NORMALS[FACELET_TO_FACE[i]]

    if idx1.size:
        normals[idx1] = rot_fn(normals[idx1], -t1_rad)
    if idx2.size:
        normals[idx2] = rot_fn(normals[idx2],  t2_rad)
    return normals


# Facelet 完整边长 (= 1.0 / 2). 与 _FACELET_HALF=0.45 区分: 那是颜色 ROI 缩边.
_FACELET_FULL_HALF: float = 0.5


def model_edges_3d(
    axis: str,
    theta1_deg: float,
    theta2_deg: float,
) -> Tuple[np.ndarray, np.ndarray]:
    """返回模型 (含形态学) 下所有 facelet 边段的 3D 端点 + 所属 facelet 法向.

    实现策略: 遍历 54 个 facelet, 每个 facelet 用 (center, u, v, size=0.5) 算
    出 4 个顶点, 拼成 4 条边. **不去重共享边** — 共享边是同 face 内的两 facelet
    或同棱上的两面 facelet, 重复一次仅在视觉上叠加, 边损失里用 min 也不会双计.

    Args:
        axis, theta1_deg, theta2_deg: 同 calculate_keypoints, 形态学层旋转参数.

    Returns:
        edges:   shape (N, 2, 3), N = 54 × 4 = 216 条边. edges[i, 0] 是 P1,
                 edges[i, 1] 是 P2, 均为 3D 模型空间坐标.
        normals: shape (N, 3), 每条边所属 facelet 的外向法向 (含旋转后),
                 用于遮挡剔除 (R @ n)[2] < 0 → 可见.
    """
    positions = facelet_positions_with_morphology(axis, theta1_deg, theta2_deg)
    uv = facelet_uv_axes_with_morphology(axis, theta1_deg, theta2_deg)
    f_normals = facelet_outward_normals_with_morphology(axis, theta1_deg, theta2_deg)

    size = _FACELET_FULL_HALF
    edges = np.empty((54 * 4, 2, 3), dtype=np.float64)
    normals_out = np.empty((54 * 4, 3), dtype=np.float64)

    for i in range(54):
        c = positions[i]
        u = uv[i, 0]
        v = uv[i, 1]
        # 4 顶点 (顺时针: +u+v, -u+v, -u-v, +u-v)
        q = np.array([
            c + size * u + size * v,
            c - size * u + size * v,
            c - size * u - size * v,
            c + size * u - size * v,
        ])
        for j in range(4):
            edges[i * 4 + j, 0] = q[j]
            edges[i * 4 + j, 1] = q[(j + 1) % 4]
            normals_out[i * 4 + j] = f_normals[i]

    return edges, normals_out
