"""Module C 主体 — 位姿 + 形态学一锅炖 LM 求解.

约束:
    1. axis 固定 = 'z' (U/D 层绕 Z 轴, 不枚举 x/y/z 假设).
       其他方向的"旋转中"由整体 rvec 兼并.
    2. YOLO centers 可能只有 1-2 个, P3P 不可用 → 走 60 个 rvec₀ 粗扫 + LM 精化.

8 维参数:
    params = [rvec₃, tvec₃, θ₁_rad, θ₂_rad]

3 项残差 (concat 后给 least_squares):
    r_center (yolo→model, 1-to-1 chamfer, weight=2.0)
    r_corner (yolo→model, 1-to-1 chamfer, weight=1.0)
    r_edge   (hough→model, 8-bucket directional chamfer, weight=1.0)

Chamfer 方向统一为 "观测→模型": YOLO/Hough 只会漏不会幻觉, 所以每个观测必须能解释
为某个 visible 模型实体. 反向会让 "只有 1 个面可见" 的 degenerate 姿态因为模型边少而
人为获得低分.

主入口: solve_pose_v1(yolo_centers_2d, yolo_corners_2d, hough_segs, hough_buckets, cube_bbox, K)
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

try:
    import numba
except ImportError:
    # Fallback: create a dummy numba module with a no-op jit decorator
    import types
    numba = types.ModuleType("numba")
    def _noop_jit(*args, **kwargs):
        if len(args) == 1 and callable(args[0]):
            return args[0]
        def wrapper(fn):
            return fn
        return wrapper
    numba.jit = _noop_jit
from scipy.optimize import least_squares, linear_sum_assignment

from core.utils import (
    CENTERS_3D,
    CORNER_NAMES,
    FACE_NORMALS,
    HALF,
    get_dynamic_corners,
    model_edges_3d,
    visible_faces,
)


# ---------------------------------------------------------------------------
# 常量与查表
# ---------------------------------------------------------------------------

# 8 角邻接面 (X-face, Y-face, Z-face). 用于 corner visibility 判定.
# Color 字母 → face 字母: G→F, B→B, R→R, O→L, W→U, Y→D
_COLOR_TO_FACE = {'G': 'F', 'B': 'B', 'R': 'R', 'O': 'L', 'W': 'U', 'Y': 'D'}
CORNER_ADJACENT_FACES: Dict[str, Tuple[str, str, str]] = {
    name: tuple(_COLOR_TO_FACE[c] for c in name.split('_'))
    for name in CORNER_NAMES
}

# 8 桶方向 (每 22.5°), 与 r_edge 内部一致.
N_DIR_BINS: int = 8
EDGE_UNMATCHED_PENALTY_PX: float = 30.0  # 没匹配上的 hough seg 残差
EDGE_SAMPLE_TS: np.ndarray = np.linspace(0.2, 0.8, 3)  # 边上 3 个采样点 (避开端点)
N_HOUGH_MAX: int = 150  # r_edge 残差固定长度 = N_HOUGH_MAX * len(EDGE_SAMPLE_TS)

# bbox → tvec₀ 时假定的 cube 投影外接尺寸 (略大于真实 3.0 给斜视余量).
TVEC_BBOX_CUBE_SIZE: float = 3.5

# θ₁/θ₂ 的 LM bounds (弧度).
THETA_BOUND_RAD: float = math.radians(45.0)


# ---------------------------------------------------------------------------
# 初值生成: tvec₀ from bbox, 60 个 rvec₀ candidates
# ---------------------------------------------------------------------------

def estimate_tvec_from_bbox(
    cube_bbox: Tuple[int, int, int, int],
    K: np.ndarray,
    cube_size: float = TVEC_BBOX_CUBE_SIZE,
) -> np.ndarray:
    """从 cube_bbox 反推 tvec 初值, shape (3, 1).

    z = fx * cube_size / bbox_short  (针孔模型的小投影近似)
    tx = (bbox_cx - cx_img) * z / fx
    ty = (bbox_cy - cy_img) * z / fy
    """
    x, y, w, h = cube_bbox
    bbox_cx = x + w / 2.0
    bbox_cy = y + h / 2.0
    bbox_short = float(min(w, h))
    if bbox_short < 1:
        raise ValueError(f"cube_bbox short side too small: {bbox_short}")
    fx, fy = float(K[0, 0]), float(K[1, 1])
    cx_img, cy_img = float(K[0, 2]), float(K[1, 2])
    z = fx * cube_size / bbox_short
    tx = (bbox_cx - cx_img) * z / fx
    ty = (bbox_cy - cy_img) * z / fy
    return np.array([[tx], [ty], [z]], dtype=np.float64)


def _halton(i: int, base: int) -> float:
    """Halton 低差异序列第 i 项 (1-indexed)."""
    f = 1.0
    r = 0.0
    while i > 0:
        f /= base
        r += f * (i % base)
        i //= base
    return r


def _quat_to_rvec(w_q: float, x: float, y: float, z: float) -> np.ndarray:
    """单位四元数 (w, x, y, z) → Rodrigues 向量 (3, 1)."""
    R = np.array([
        [1 - 2*(y*y + z*z),    2*(x*y - z*w_q),   2*(x*z + y*w_q)],
        [2*(x*y + z*w_q),  1 - 2*(x*x + z*z),     2*(y*z - x*w_q)],
        [2*(x*z - y*w_q),  2*(y*z + x*w_q),   1 - 2*(x*x + y*y)],
    ], dtype=np.float64)
    rvec, _ = cv2.Rodrigues(R)
    return rvec.reshape(3, 1)


def _anchor_rvecs() -> List[np.ndarray]:
    """常见拍摄视角的固定锚点 (魔方典型 1/2/3 面可见姿态), 含立方体对称的 24 个旋转的代表性子集."""
    anchors: List[np.ndarray] = []

    # 1) Identity + 6 个 face-on (±90° around X/Y/Z)
    anchors.append(np.zeros((3, 1)))
    for ax in range(3):
        for sign in (+1, -1):
            v = np.zeros((3, 1))
            v[ax, 0] = sign * math.pi / 2.0
            anchors.append(v)
    # 8 个 iso (corner-on): Rx(±55°) @ Ry(±30°/±150°)  ← 涵盖 8 个角顶视角
    for sx in (+1, -1):
        for sy in (+1, -1):
            for sy2 in (0, 1):
                Rx, _ = cv2.Rodrigues(np.array([math.radians(sx * 55.0), 0.0, 0.0]))
                yaw = sy * 30.0 + sy2 * 180.0
                Ry, _ = cv2.Rodrigues(np.array([0.0, math.radians(yaw), 0.0]))
                R = Rx @ Ry
                rv, _ = cv2.Rodrigues(R)
                anchors.append(rv.reshape(3, 1))
    # 6 个 edge-on (45° tilt around X/Y/Z 单轴)
    for ax in range(3):
        for sign in (+1, -1):
            v = np.zeros((3, 1))
            v[ax, 0] = sign * math.pi / 4.0
            anchors.append(v)
    return anchors


def enumerate_rvec_candidates(n: int = 200) -> List[np.ndarray]:
    """生成 n 个 rvec₀ 在 SO(3) 上均匀分布, 每个 shape (3, 1).

    Strategy: 21 个固定锚点 (常见拍摄视角) + (n - 21) 个 Halton-Shoemake 均匀样本.
    Shoemake 公式要求 3 个独立均匀 [0,1) 输入 → 用 Halton(2), Halton(3), Halton(5).
    """
    rvecs: List[np.ndarray] = []
    rvecs.extend(_anchor_rvecs())  # 21 anchors
    n_halton = max(0, n - len(rvecs))
    for i in range(1, n_halton + 1):
        u1 = _halton(i, 2)
        u2 = _halton(i, 3)
        u3 = _halton(i, 5)
        s1 = math.sqrt(1.0 - u1)
        s2 = math.sqrt(u1)
        a1 = 2.0 * math.pi * u2
        a2 = 2.0 * math.pi * u3
        x = s1 * math.sin(a1)
        y = s1 * math.cos(a1)
        z = s2 * math.sin(a2)
        w_q = s2 * math.cos(a2)
        rvecs.append(_quat_to_rvec(w_q, x, y, z))
    return rvecs[:n] if len(rvecs) > n else rvecs


# ---------------------------------------------------------------------------
# 可见性判定 (model 空间)
# ---------------------------------------------------------------------------

def _visible_center_indices(rvec: np.ndarray, eps: float = 1e-3) -> np.ndarray:
    """返回 6 个 CENTERS_3D 中朝镜头的索引数组. CENTERS_3D 的顺序: W, Y, G, B, O, R."""
    R_mat, _ = cv2.Rodrigues(rvec)
    # CENTERS_3D 第 i 行 = HALF * 该面法向, 所以 z_cam < 0 等价于 visible
    centers_cam = CENTERS_3D @ R_mat.T  # (6, 3)
    visible = np.where(centers_cam[:, 2] < -eps)[0]
    return visible


def _visible_corner_indices(rvec: np.ndarray) -> np.ndarray:
    """8 角的 visibility = 至少 1 个邻接面 visible.

    注意: 这里用 base 邻接关系判定, 忽略 θ 形态学旋转对邻接面的微调
    (θ < 45° 时 corner 不会跨到对面侧面, 误差可控).
    """
    visible_face_set = visible_faces(rvec)
    out = []
    for i, name in enumerate(CORNER_NAMES):
        adj = CORNER_ADJACENT_FACES[name]
        if any(face in visible_face_set for face in adj):
            out.append(i)
    return np.array(out, dtype=int)


# ---------------------------------------------------------------------------
# 残差子函数
# ---------------------------------------------------------------------------

def r_center_residual(
    rvec: np.ndarray,
    tvec: np.ndarray,
    yolo_centers_2d: Optional[np.ndarray],
    K: np.ndarray,
    weight: float = 2.0,
    n_yolo_max: int = 6,
    fallback_penalty_px: float = 100.0,
) -> np.ndarray:
    """1-to-1 chamfer (yolo→model) 残差, 固定 size 2 * n_yolo_max.

    方向理由: YOLO 只会漏检, 不会幻觉额外中心. 所以每个 yolo center 必须能 NN
    到某个 model visible center; 反过来 model 多出的可见中心是 yolo 漏掉的, 不计 cost.
    若 model 完全无可见中心 (rvec 把所有面背朝镜头), 每个 yolo 计 fallback_penalty.
    长度按 6 (中心数上限) 零填充, 多余位为 0.
    """
    out = np.zeros(2 * n_yolo_max, dtype=np.float64)
    if yolo_centers_2d is None or len(yolo_centers_2d) == 0:
        return out
    yolo_pts = np.asarray(yolo_centers_2d, dtype=np.float64)
    n_yolo = min(yolo_pts.shape[0], n_yolo_max)
    yolo_pts = yolo_pts[:n_yolo]

    vis_idx = _visible_center_indices(rvec)
    if vis_idx.size == 0:
        out[:2*n_yolo] = (fallback_penalty_px * weight)
        return out

    visible_centers_3d = CENTERS_3D[vis_idx]
    proj_2d, _ = cv2.projectPoints(visible_centers_3d, rvec, tvec, K, None)
    proj_2d = proj_2d.reshape(-1, 2)  # (k, 2)

    # yolo→model: 每个 yolo 找最近的 model proj
    diff = yolo_pts[:, None, :] - proj_2d[None, :, :]  # (N, k, 2)
    dist = np.linalg.norm(diff, axis=2)  # (N, k)
    nearest = dist.argmin(axis=1)
    matched = proj_2d[nearest]
    res = (yolo_pts - matched) * weight  # (N, 2)
    out[:2 * n_yolo] = res.flatten()
    return out


def r_corner_residual(
    rvec: np.ndarray,
    tvec: np.ndarray,
    theta1_deg: float,
    theta2_deg: float,
    yolo_corners_2d: Optional[np.ndarray],
    K: np.ndarray,
    weight: float = 1.0,
    n_yolo_max: int = 8,
    fallback_penalty_px: float = 100.0,
) -> np.ndarray:
    """yolo→model 1-to-1 chamfer, 固定 size 2 * n_yolo_max."""
    out = np.zeros(2 * n_yolo_max, dtype=np.float64)
    if yolo_corners_2d is None or len(yolo_corners_2d) == 0:
        return out
    yolo_pts = np.asarray(yolo_corners_2d, dtype=np.float64)
    n_yolo = min(yolo_pts.shape[0], n_yolo_max)
    yolo_pts = yolo_pts[:n_yolo]

    vis_idx = _visible_corner_indices(rvec)
    if vis_idx.size == 0:
        out[:2*n_yolo] = (fallback_penalty_px * weight)
        return out

    corners_3d = get_dynamic_corners('z', theta1_deg, theta2_deg)
    visible_corners_3d = corners_3d[vis_idx]
    proj_2d, _ = cv2.projectPoints(visible_corners_3d, rvec, tvec, K, None)
    proj_2d = proj_2d.reshape(-1, 2)

    diff = yolo_pts[:, None, :] - proj_2d[None, :, :]
    dist = np.linalg.norm(diff, axis=2)
    nearest = dist.argmin(axis=1)
    matched = proj_2d[nearest]
    res = (yolo_pts - matched) * weight
    out[:2 * n_yolo] = res.flatten()
    return out


@numba.jit(nopython=True, cache=True)
def line_angle_bucket(seg_or_pts: np.ndarray, n_bins: int = N_DIR_BINS) -> int:
    """seg = (x1,y1,x2,y2) 或 ((x1,y1),(x2,y2)). 返回 [0, n_bins) 的方向桶."""
    arr = np.asarray(seg_or_pts).flatten()
    dx = arr[2] - arr[0]
    dy = arr[3] - arr[1]
    a = math.atan2(dy, dx)
    if a < 0:
        a += math.pi
    if a >= math.pi:
        a -= math.pi
    idx = int(a / (math.pi / n_bins))
    return min(idx, n_bins - 1)


@numba.jit(nopython=True, cache=True)
def _point_to_segment_dist(
    px: float, py: float,
    ax: float, ay: float,
    bx: float, by: float,
) -> float:
    """Numba 加速: point (px,py) → segment A→B 的垂线距离 (标量参数)."""
    abx = bx - ax
    aby = by - ay
    l2 = abx * abx + aby * aby
    if l2 < 1e-9:
        dx = px - ax
        dy = py - ay
        return math.sqrt(dx * dx + dy * dy)
    t = ((px - ax) * abx + (py - ay) * aby) / l2
    if t < 0.0:
        t = 0.0
    elif t > 1.0:
        t = 1.0
    cx = ax + t * abx
    cy = ay + t * aby
    dx = px - cx
    dy = py - cy
    return math.sqrt(dx * dx + dy * dy)


@numba.jit(nopython=True, cache=True)
def _batched_point_to_segment_dists(
    hough_segs: np.ndarray,      # (n_hough, 4) [x1,y1,x2,y2]
    hough_buckets: np.ndarray,   # (n_hough,) int32 方向桶
    model_P1: np.ndarray,        # (M, 2) 每条 visible model edge 的 P1
    model_P2: np.ndarray,        # (M, 2) 每条 visible model edge 的 P2
    model_buckets: np.ndarray,   # (M,) int32 方向桶
    sample_ts: np.ndarray,       # (n_samples,) 边上采样比例 [0.2, 0.5, 0.8]
    unmatched_penalty: float,
) -> np.ndarray:
    """Numba 批量: 所有 hough seg → 同桶最近 model edge 的采样点到线段距离.

    Returns: (n_hough * n_samples,) 展平的原始距离 (未乘 weight/eff_w).
    """
    n_hough = hough_segs.shape[0]
    n_samples = sample_ts.shape[0]
    n_edges = model_P1.shape[0]
    out = np.empty(n_hough * n_samples, dtype=np.float64)
    tmp_dists = np.empty(n_samples, dtype=np.float64)

    for i in range(n_hough):
        base = i * n_samples
        ax = hough_segs[i, 0]
        ay = hough_segs[i, 1]
        bx = hough_segs[i, 2]
        by = hough_segs[i, 3]
        bucket = hough_buckets[i]

        best_mean = unmatched_penalty
        best_dists = np.empty(n_samples, dtype=np.float64)
        found = False

        for j in range(n_edges):
            if model_buckets[j] != bucket:
                continue

            p1x = model_P1[j, 0]
            p1y = model_P1[j, 1]
            p2x = model_P2[j, 0]
            p2y = model_P2[j, 1]

            mean_d = 0.0
            for k in range(n_samples):
                t = sample_ts[k]
                px = ax + t * (bx - ax)
                py = ay + t * (by - ay)
                d = _point_to_segment_dist(px, py, p1x, p1y, p2x, p2y)
                tmp_dists[k] = d
                mean_d += d
            mean_d /= n_samples

            if mean_d < best_mean:
                best_mean = mean_d
                for k in range(n_samples):
                    best_dists[k] = tmp_dists[k]
                found = True

        if found and best_mean < unmatched_penalty:
            for k in range(n_samples):
                out[base + k] = best_dists[k]
        else:
            for k in range(n_samples):
                out[base + k] = unmatched_penalty

    return out


def r_edge_residual(
    rvec: np.ndarray,
    tvec: np.ndarray,
    theta1_deg: float,
    theta2_deg: float,
    hough_segs: Optional[np.ndarray],
    hough_buckets: Optional[np.ndarray],
    K: np.ndarray,
    weight: float = 1.0,
    n_hough_max: int = N_HOUGH_MAX,
    unmatched_penalty: float = EDGE_UNMATCHED_PENALTY_PX,
    adaptive: bool = True,
) -> np.ndarray:
    """Directional chamfer (hough→model): 每条 hough seg → 同方向桶最近 visible model edge.

    与 center/corner 同向: 观测 → 模型. Hough 只会漏不会幻觉, 所以每条 hough 必须能
    解释为某条 visible model edge; visible 但没被 hough 命中的 model edge 不计 cost
    (= "yolo / hough 漏掉了").

    返回固定 size n_hough_max * 3 (默认 150 × 3 = 450):
        - 超出 n_hough_max 或没有 hough 时, 多余槽位 = 0.
        - 有 hough 但同桶无 visible model edge → unmatched_penalty.
        - 有 hough 且匹配到 visible model edge → (per-sample 点-线段距离) * weight.

    Adaptive: 当 adaptive=True (默认), 内部按 1/sqrt(n_hough) 缩放 weight, 使
    cost_edge = 0.5 * Σ r² ≈ weight² × mean(per-sample d²), 大致与 Hough 数无关.
    这是为了让 edge 项不要因为 Hough 多就主导整个 joint cost (center/corner 项各只有
    O(10) 个残差, edge 项有 O(n_hough × 3) 个).
    """
    n_samples = len(EDGE_SAMPLE_TS)
    out = np.zeros(n_hough_max * n_samples, dtype=np.float64)

    if hough_segs is None or len(hough_segs) == 0:
        return out
    hough_segs = np.asarray(hough_segs, dtype=np.float64)
    hough_buckets = np.asarray(hough_buckets, dtype=np.int32)
    n_hough = int(min(hough_segs.shape[0], n_hough_max))
    hough_segs = hough_segs[:n_hough]
    hough_buckets = hough_buckets[:n_hough]

    # 自适应权重: 把 cost_edge 归一到与 n_hough 无关的量级.
    if adaptive:
        eff_w = weight / math.sqrt(max(n_hough, 1))
    else:
        eff_w = weight

    edges_3d, normals_3d = model_edges_3d('z', theta1_deg, theta2_deg)  # (216,2,3), (216,3)
    R_mat, _ = cv2.Rodrigues(rvec)
    n_cam = normals_3d @ R_mat.T
    visible_mask = n_cam[:, 2] < -1e-3
    if not visible_mask.any():
        # 模型完全背朝镜头 → 所有 hough 视为 unmatched
        out[:n_hough * n_samples] = unmatched_penalty * eff_w
        return out

    vis_idx = np.where(visible_mask)[0]
    edges_visible = edges_3d[vis_idx]  # (M, 2, 3)
    pts_3d = edges_visible.reshape(-1, 3)
    pts_2d, _ = cv2.projectPoints(pts_3d, rvec, tvec, K, None)
    pts_2d = pts_2d.reshape(-1, 2, 2)  # (M, 2, 2)
    M = pts_2d.shape[0]

    # 计算每条 visible model edge 在 2D 的方向桶
    model_buckets = np.empty(M, dtype=np.int32)
    for j in range(M):
        P1, P2 = pts_2d[j, 0], pts_2d[j, 1]
        model_buckets[j] = line_angle_bucket(np.array([P1[0], P1[1], P2[0], P2[1]]))

    # Numba 批量: 所有 hough seg → 同桶最近 model edge 的距离
    raw_dist = _batched_point_to_segment_dists(
        hough_segs, hough_buckets,
        pts_2d[:, 0, :], pts_2d[:, 1, :],
        model_buckets,
        EDGE_SAMPLE_TS,
        unmatched_penalty,
    )
    out[:len(raw_dist)] = raw_dist * eff_w
    return out


def r_bbox_residual(
    rvec: np.ndarray,
    tvec: np.ndarray,
    theta1_deg: float,
    theta2_deg: float,
    cube_bbox: Optional[Tuple[int, int, int, int]],
    K: np.ndarray,
    weight: float = 0.5,
    margin_guess_px: float = 8.0,
) -> np.ndarray:
    """4 残差: 投影 8 角的 (x_min, y_min, x_max, y_max) vs cube_bbox 边的差 (减 margin_guess).

    cube_bbox 通常带 margin_guess_px 余量 (simulation 固定 8 px, 真实 YOLO ≈ 0-5 px).
    残差 = proj_extent - bbox_inner_extent.

    为什么加这一项 (除 center/corner/edge 外):
        - 当 yolo_centers ≤ 1 且 yolo_corners ≤ 3 (e.g., 06_close_skew), 局部 chamfer
          能解释多个不同 rvec, bbox 是少数对 rvec 整体形态 (aspect ratio) 敏感的约束.
        - top-down vs side-on 看起来 bbox 都接近正方形, 但 bbox 边长能间接锁 tvec_z.
        - 4 个残差量级小, 权重 0.5 不会主导, 仅当 rvec/tvec 严重错时才显著放大.

    Returns: shape (4,) 残差向量. cube_bbox 为 None 时全 0.
    """
    out = np.zeros(4, dtype=np.float64)
    if cube_bbox is None:
        return out

    x, y, w, h = cube_bbox
    bbox_x_min = float(x)
    bbox_y_min = float(y)
    bbox_x_max = float(x + w)
    bbox_y_max = float(y + h)

    corners_3d = get_dynamic_corners('z', theta1_deg, theta2_deg)
    pts_2d, _ = cv2.projectPoints(corners_3d, rvec, tvec, K, None)
    pts_2d = pts_2d.reshape(-1, 2)
    proj_x_min = float(pts_2d[:, 0].min())
    proj_y_min = float(pts_2d[:, 1].min())
    proj_x_max = float(pts_2d[:, 0].max())
    proj_y_max = float(pts_2d[:, 1].max())

    out[0] = (proj_x_min - (bbox_x_min + margin_guess_px)) * weight
    out[1] = (proj_y_min - (bbox_y_min + margin_guess_px)) * weight
    out[2] = (proj_x_max - (bbox_x_max - margin_guess_px)) * weight
    out[3] = (proj_y_max - (bbox_y_max - margin_guess_px)) * weight
    return out


# ---------------------------------------------------------------------------
# 联合残差 (LM 入口) + 主求解器
# ---------------------------------------------------------------------------

def joint_residual(
    params: np.ndarray,
    yolo_centers_2d: Optional[np.ndarray],
    yolo_corners_2d: Optional[np.ndarray],
    hough_segs: Optional[np.ndarray],
    hough_buckets: Optional[np.ndarray],
    K: np.ndarray,
    cube_bbox: Optional[Tuple[int, int, int, int]] = None,
    w_center: float = 2.0,
    w_corner: float = 1.0,
    w_edge: float = 1.0,
    w_bbox: float = 0.5,
) -> np.ndarray:
    """params = [rvec₃, tvec₃, θ₁_rad, θ₂_rad]."""
    rvec = params[0:3].reshape(3, 1)
    tvec = params[3:6].reshape(3, 1)
    theta1_deg = math.degrees(params[6])
    theta2_deg = math.degrees(params[7])

    rc = r_center_residual(rvec, tvec, yolo_centers_2d, K, weight=w_center)
    rv = r_corner_residual(rvec, tvec, theta1_deg, theta2_deg, yolo_corners_2d, K, weight=w_corner)
    re = r_edge_residual(rvec, tvec, theta1_deg, theta2_deg,
                         hough_segs, hough_buckets, K, weight=w_edge)
    rb = r_bbox_residual(rvec, tvec, theta1_deg, theta2_deg, cube_bbox, K, weight=w_bbox)
    return np.concatenate([rc, rv, re, rb])


# ---------------------------------------------------------------------------
# 硬对应 (Hungarian) + 基于对应的残差
# ---------------------------------------------------------------------------

def establish_correspondences(
    rvec: np.ndarray,
    tvec: np.ndarray,
    theta1_deg: float,
    theta2_deg: float,
    yolo_centers_2d: Optional[np.ndarray],
    yolo_corners_2d: Optional[np.ndarray],
    K: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """基于当前 (rvec,tvec,theta) 投影建立 yolo→model 的硬 1-to-1 对应 (匈牙利算法).

    center_map[i] = yolo center i 匹配的 model center 全局索引, -1=未匹配.
    corner_map[i] = yolo corner i 匹配的 model corner 全局索引, -1=未匹配.
    """
    n_c = len(yolo_centers_2d) if yolo_centers_2d is not None else 0
    n_v = len(yolo_corners_2d) if yolo_corners_2d is not None else 0
    center_map = np.full(n_c, -1, dtype=int)
    corner_map = np.full(n_v, -1, dtype=int)

    # Centers: 6 个静态点
    if n_c > 0 and yolo_centers_2d is not None:
        vis_c = _visible_center_indices(rvec)
        if vis_c.size > 0:
            proj_c, _ = cv2.projectPoints(CENTERS_3D[vis_c], rvec, tvec, K, None)
            proj_c = proj_c.reshape(-1, 2)
            yolo_c = np.asarray(yolo_centers_2d, dtype=np.float64)
            cost = np.linalg.norm(yolo_c[:, None, :] - proj_c[None, :, :], axis=2)
            y_idx, m_local_idx = linear_sum_assignment(cost)
            for yi, mi in zip(y_idx, m_local_idx):
                center_map[yi] = int(vis_c[mi])

    # Corners: 8 个动态点 (受 theta 影响)
    if n_v > 0 and yolo_corners_2d is not None:
        vis_v = _visible_corner_indices(rvec)
        if vis_v.size > 0:
            corners_3d = get_dynamic_corners('z', theta1_deg, theta2_deg)
            proj_v, _ = cv2.projectPoints(corners_3d[vis_v], rvec, tvec, K, None)
            proj_v = proj_v.reshape(-1, 2)
            yolo_v = np.asarray(yolo_corners_2d, dtype=np.float64)
            cost = np.linalg.norm(yolo_v[:, None, :] - proj_v[None, :, :], axis=2)
            y_idx, m_local_idx = linear_sum_assignment(cost)
            for yi, mi in zip(y_idx, m_local_idx):
                corner_map[yi] = int(vis_v[mi])

    return center_map, corner_map


def joint_residual_hard(
    params: np.ndarray,
    center_map: np.ndarray,
    corner_map: np.ndarray,
    yolo_centers_2d: Optional[np.ndarray],
    yolo_corners_2d: Optional[np.ndarray],
    hough_segs: Optional[np.ndarray],
    hough_buckets: Optional[np.ndarray],
    K: np.ndarray,
    cube_bbox: Optional[Tuple[int, int, int, int]] = None,
    w_center: float = 2.0,
    w_corner: float = 1.0,
    w_edge: float = 1.0,
    w_bbox: float = 0.5,
    fallback_penalty_px: float = 100.0,
) -> np.ndarray:
    """使用硬对应的 joint residual. center/corner 不再用 NN, 而用预计算 1-to-1 对应.

    params = [rvec₃, tvec₃, θ₁_rad, θ₂_rad].
    """
    rvec = params[0:3].reshape(3, 1)
    tvec = params[3:6].reshape(3, 1)
    theta1_deg = math.degrees(params[6])
    theta2_deg = math.degrees(params[7])

    n_c = len(yolo_centers_2d) if yolo_centers_2d is not None else 0
    n_v = len(yolo_corners_2d) if yolo_corners_2d is not None else 0

    # Center residual: 每个 yolo center 只对已匹配的 model center 计算距离
    rc = np.zeros(2 * n_c, dtype=np.float64)
    if n_c > 0 and yolo_centers_2d is not None:
        proj_all_c, _ = cv2.projectPoints(CENTERS_3D, rvec, tvec, K, None)
        proj_all_c = proj_all_c.reshape(-1, 2)
        yolo_c = np.asarray(yolo_centers_2d, dtype=np.float64)
        for i in range(n_c):
            m_idx = int(center_map[i])
            if m_idx >= 0:
                rc[2 * i:2 * i + 2] = (yolo_c[i] - proj_all_c[m_idx]) * w_center
            else:
                rc[2 * i:2 * i + 2] = fallback_penalty_px * w_center

    # Corner residual
    rv = np.zeros(2 * n_v, dtype=np.float64)
    if n_v > 0 and yolo_corners_2d is not None:
        corners_3d = get_dynamic_corners('z', theta1_deg, theta2_deg)
        proj_all_v, _ = cv2.projectPoints(corners_3d, rvec, tvec, K, None)
        proj_all_v = proj_all_v.reshape(-1, 2)
        yolo_v = np.asarray(yolo_corners_2d, dtype=np.float64)
        for i in range(n_v):
            m_idx = int(corner_map[i])
            if m_idx >= 0:
                rv[2 * i:2 * i + 2] = (yolo_v[i] - proj_all_v[m_idx]) * w_corner
            else:
                rv[2 * i:2 * i + 2] = fallback_penalty_px * w_corner

    re = r_edge_residual(rvec, tvec, theta1_deg, theta2_deg,
                         hough_segs, hough_buckets, K, weight=w_edge)
    rb = r_bbox_residual(rvec, tvec, theta1_deg, theta2_deg, cube_bbox, K, weight=w_bbox)
    return np.concatenate([rc, rv, re, rb])


def refine_tvec_for_rvec(
    rvec: np.ndarray,
    tvec0: np.ndarray,
    yolo_centers_2d: Optional[np.ndarray],
    yolo_corners_2d: Optional[np.ndarray],
    K: np.ndarray,
    n_iter: int = 2,
) -> np.ndarray:
    """给定 rvec, 用 yolo→model NN 配对 + 闭式 Gauss-Newton 步迭代修正 tvec.

    解决 bbox 推导的 tvec₀ 与真值偏差 (典型 20-30%) 在粗扫阶段对 rvec 评分的污染.
    每步: 投影 visible 模型点 → 每个 yolo 找最近 model proj → 求 (Δtx, Δty, Δtz) 最小二乘.

    Args:
        rvec:    (3, 1)
        tvec0:   (3, 1) 初始
        yolo_centers_2d, yolo_corners_2d: 观测
        K:       (3, 3)
        n_iter:  GN 步数 (2 步通常即收敛)

    Returns:
        tvec:    (3, 1) 修正后
    """
    tvec = tvec0.copy()
    fx, fy = float(K[0, 0]), float(K[1, 1])
    cx, cy = float(K[0, 2]), float(K[1, 2])

    has_centers = yolo_centers_2d is not None and len(yolo_centers_2d) > 0
    has_corners = yolo_corners_2d is not None and len(yolo_corners_2d) > 0
    if not (has_centers or has_corners):
        return tvec

    R_mat, _ = cv2.Rodrigues(rvec)
    vis_c = _visible_center_indices(rvec) if has_centers else np.array([], dtype=int)
    vis_v = _visible_corner_indices(rvec) if has_corners else np.array([], dtype=int)

    if vis_c.size == 0 and vis_v.size == 0:
        return tvec0  # 无 visible 模型点 → 无法配对

    corners_3d = get_dynamic_corners('z', 0.0, 0.0)
    # 分别构造: yolo 点段 + 对应 model 段
    sections: List[Tuple[np.ndarray, np.ndarray]] = []  # [(yolo_pts, model_3d_visible), ...]
    if has_centers and vis_c.size > 0:
        sections.append((np.asarray(yolo_centers_2d, dtype=np.float64), CENTERS_3D[vis_c]))
    if has_corners and vis_v.size > 0:
        sections.append((np.asarray(yolo_corners_2d, dtype=np.float64), corners_3d[vis_v]))
    if not sections:
        return tvec0

    for _ in range(n_iter):
        # 投影所有 visible 模型点
        J_rows: List[np.ndarray] = []
        r_rows: List[np.ndarray] = []
        for yolo_pts, model_3d_vis in sections:
            proj_2d, _ = cv2.projectPoints(model_3d_vis, rvec, tvec, K, None)
            proj_2d = proj_2d.reshape(-1, 2)  # (k, 2)
            # 每个 yolo 找最近 model proj
            diff = yolo_pts[:, None, :] - proj_2d[None, :, :]  # (N, k, 2)
            d = np.linalg.norm(diff, axis=2)
            nearest = d.argmin(axis=1)  # (N,)
            matched_proj = proj_2d[nearest]
            # 对应 model 3D, 用于计算 Jacobian
            matched_3d = model_3d_vis[nearest]
            pts_cam = (matched_3d @ R_mat.T) + tvec.reshape(1, 3)
            z_c = pts_cam[:, 2]
            if (z_c <= 0).any():
                return tvec0
            err_px = yolo_pts - matched_proj  # (N, 2)
            J_section = np.zeros((2 * yolo_pts.shape[0], 3), dtype=np.float64)
            J_section[0::2, 0] = fx / z_c
            J_section[0::2, 2] = -(matched_proj[:, 0] - cx) / z_c
            J_section[1::2, 1] = fy / z_c
            J_section[1::2, 2] = -(matched_proj[:, 1] - cy) / z_c
            J_rows.append(J_section)
            r_rows.append(err_px.flatten())
        J = np.concatenate(J_rows, axis=0)
        r = np.concatenate(r_rows, axis=0)
        try:
            delta, *_ = np.linalg.lstsq(J, r, rcond=None)
        except np.linalg.LinAlgError:
            return tvec0
        if abs(delta[2]) > 0.5 * float(tvec[2, 0]):
            delta[2] = math.copysign(0.5 * float(tvec[2, 0]), delta[2])
        tvec = tvec + delta.reshape(3, 1)

    return tvec


def _visible_count_mismatch_penalty(
    rvec: np.ndarray,
    yolo_centers_2d: Optional[np.ndarray],
    yolo_corners_2d: Optional[np.ndarray],
    per_unit_px: float = 40.0,
) -> float:
    """惩罚: 模型 visible 数 < yolo 观测数 (rvec 让该看的面 / 角不可见 是结构性错误).

    反向 (模型 > yolo) 不惩罚 — yolo 漏检在 1-to-1 chamfer 里已经隐含支付了.
    """
    pen = 0.0
    n_yolo_c = len(yolo_centers_2d) if (yolo_centers_2d is not None) else 0
    n_yolo_v = len(yolo_corners_2d) if (yolo_corners_2d is not None) else 0
    if n_yolo_c > 0:
        miss = max(0, n_yolo_c - _visible_center_indices(rvec).size)
        pen += 0.5 * (miss * per_unit_px) ** 2
    if n_yolo_v > 0:
        miss = max(0, n_yolo_v - _visible_corner_indices(rvec).size)
        pen += 0.5 * (miss * per_unit_px) ** 2
    return pen


def coarse_search(
    yolo_centers_2d: Optional[np.ndarray],
    yolo_corners_2d: Optional[np.ndarray],
    cube_bbox: Tuple[int, int, int, int],
    K: np.ndarray,
    n_candidates: int = 200,
    top_k: int = 5,
    w_center: float = 2.0,
    w_corner: float = 1.0,
    refine_tvec: bool = True,
) -> Dict:
    """对 n_candidates 个 rvec₀ 算 (center+corner) chamfer, 取 top_k 候选.

    每个候选先用 refine_tvec_for_rvec 闭式校正 tvec, 解耦 bbox 反推误差对评分的污染.
    再加 visible-count-mismatch 惩罚, 避免错位 rvec 因为遮挡掩盖了配对失误.

    Returns:
        {
            'tvec0': (3,1)  bbox 初值,
            'rvec_candidates': List[(3,1)],
            'tvec_refined': List[(3,1)]  per-candidate 校正后,
            'scores': (n_candidates,),
            'top_k_idx': np.ndarray (top_k,),
        }
    """
    tvec0 = estimate_tvec_from_bbox(cube_bbox, K)
    candidates = enumerate_rvec_candidates(n_candidates)
    scores = np.full(n_candidates, np.inf, dtype=np.float64)
    tvec_refined: List[np.ndarray] = [tvec0.copy() for _ in range(n_candidates)]

    if refine_tvec:
        # Stage 1: 快速预筛 — 所有候选只用 tvec0 (不 refine), 快速评分
        fast_scores = np.full(n_candidates, np.inf, dtype=np.float64)
        for i, rvec0 in enumerate(candidates):
            tv = tvec0
            if tv[2, 0] <= 0.5:
                continue
            rc = r_center_residual(rvec0, tv, yolo_centers_2d, K, weight=w_center)
            rv = r_corner_residual(rvec0, tv, 0.0, 0.0, yolo_corners_2d, K, weight=w_corner)
            pen = _visible_count_mismatch_penalty(rvec0, yolo_centers_2d, yolo_corners_2d)
            fast_scores[i] = 0.5 * float(np.sum(rc * rc) + np.sum(rv * rv)) + pen

        # Stage 2: 仅对 top (top_k * 3) 候选做 tvec refinement + 精确评分
        n_refine = min(max(top_k * 3, 1), n_candidates)
        refine_idx = np.argsort(fast_scores)[:n_refine]
        for idx in refine_idx:
            rvec0 = candidates[idx]
            tv = refine_tvec_for_rvec(rvec0, tvec0, yolo_centers_2d, yolo_corners_2d, K, n_iter=1)
            tvec_refined[idx] = tv
            if tv[2, 0] <= 0.5:
                continue
            rc = r_center_residual(rvec0, tv, yolo_centers_2d, K, weight=w_center)
            rv = r_corner_residual(rvec0, tv, 0.0, 0.0, yolo_corners_2d, K, weight=w_corner)
            pen = _visible_count_mismatch_penalty(rvec0, yolo_centers_2d, yolo_corners_2d)
            scores[idx] = 0.5 * float(np.sum(rc * rc) + np.sum(rv * rv)) + pen
    else:
        # 单阶段: 全部用 tvec0, 不做 refine
        for i, rvec0 in enumerate(candidates):
            tv = tvec0
            tvec_refined[i] = tv
            if tv[2, 0] <= 0.5:
                continue
            rc = r_center_residual(rvec0, tv, yolo_centers_2d, K, weight=w_center)
            rv = r_corner_residual(rvec0, tv, 0.0, 0.0, yolo_corners_2d, K, weight=w_corner)
            pen = _visible_count_mismatch_penalty(rvec0, yolo_centers_2d, yolo_corners_2d)
            scores[i] = 0.5 * float(np.sum(rc * rc) + np.sum(rv * rv)) + pen

    top_k_idx = np.argsort(scores)[:top_k]
    return {
        'tvec0': tvec0,
        'rvec_candidates': candidates,
        'tvec_refined': tvec_refined,
        'scores': scores,
        'top_k_idx': top_k_idx,
    }


def solve_pose_v1(
    yolo_centers_2d: Optional[np.ndarray],
    yolo_corners_2d: Optional[np.ndarray],
    hough_segs: Optional[np.ndarray],
    hough_buckets: Optional[np.ndarray],
    cube_bbox: Tuple[int, int, int, int],
    K: np.ndarray,
    n_candidates: int = 200,
    top_k: int = 12,
    w_center: float = 2.0,
    w_corner: float = 1.0,
    w_edge: float = 1.0,
    w_bbox: float = 0.5,
    max_nfev: int = 200,
    f_scale: float = 20.0,
    theta_warm_starts_deg: Tuple[Tuple[float, float], ...] = (
        (0.0, 0.0),
    ),
) -> Dict:
    """完整 Module C MVP: coarse_search → top-k LM 精化 → 选最优.

    每个 top-k rvec₀ 会用多组 theta 初值 (theta_warm_starts_deg) 各跑一次 LM,
    以躲开 (θ₁, θ₂) 平面上的局部极小. 选择按 raw 平方和 (cost_center+
    cost_corner+cost_edge+cost_bbox), 不用 soft_l1 的 res.cost — 后者会偏好
    "少量大残差被饱和" 的错误姿态.

    Returns:
        {
            'rvec', 'tvec', 'theta1_deg', 'theta2_deg', 'cost' (= raw 平方和),
            'cost_center', 'cost_corner', 'cost_edge', 'cost_bbox',
            'coarse': dict (粗扫结果),
            'all_lm_results': List[dict] (所有 LM 结果, 每个 top-k seed 多组 theta).
        }
    """
    coarse = coarse_search(yolo_centers_2d, yolo_corners_2d, cube_bbox, K,
                           n_candidates=n_candidates, top_k=top_k,
                           w_center=w_center, w_corner=w_corner)

    lower = np.array([-np.inf]*6 + [-THETA_BOUND_RAD, -THETA_BOUND_RAD])
    upper = np.array([+np.inf]*6 + [+THETA_BOUND_RAD, +THETA_BOUND_RAD])

    all_lm = []
    for idx in coarse['top_k_idx']:
        rvec0 = coarse['rvec_candidates'][int(idx)]
        tvec0_i = coarse['tvec_refined'][int(idx)]

        # ★ 基于粗扫投影建立硬 1-to-1 对应 (theta=0, 粗扫时的假设) ★
        center_map, corner_map = establish_correspondences(
            rvec0, tvec0_i, 0.0, 0.0,
            yolo_centers_2d, yolo_corners_2d, K,
        )

        for theta0_deg in theta_warm_starts_deg:
            params0 = np.concatenate([
                rvec0.flatten(), tvec0_i.flatten(),
                [math.radians(theta0_deg[0]), math.radians(theta0_deg[1])],
            ])
            try:
                res = least_squares(
                    joint_residual_hard,
                    params0,
                    args=(center_map, corner_map,
                          yolo_centers_2d, yolo_corners_2d, hough_segs, hough_buckets, K,
                          cube_bbox, w_center, w_corner, w_edge, w_bbox),
                    method='trf',
                    bounds=(lower, upper),
                    loss='soft_l1',
                    f_scale=f_scale,
                    max_nfev=max_nfev,
                )
            except Exception:
                continue
            if not np.isfinite(res.cost):
                continue
            x = res.x
            rvec_e = x[0:3].reshape(3, 1)
            tvec_e = x[3:6].reshape(3, 1)
            t1 = math.degrees(x[6])
            t2 = math.degrees(x[7])
            # cost 用硬对应重新计算，保证与 residual 一致
            rc_arr = joint_residual_hard(
                x, center_map, corner_map,
                yolo_centers_2d, yolo_corners_2d, hough_segs, hough_buckets, K,
                cube_bbox, w_center, w_corner, w_edge, w_bbox,
            )
            # 拆分各项 cost (按残差长度)
            n_c = len(yolo_centers_2d) if yolo_centers_2d is not None else 0
            n_v = len(yolo_corners_2d) if yolo_corners_2d is not None else 0
            n_e = N_HOUGH_MAX * len(EDGE_SAMPLE_TS)
            rc = rc_arr[0:2 * n_c]
            rv = rc_arr[2 * n_c:2 * n_c + 2 * n_v]
            re = rc_arr[2 * n_c + 2 * n_v:2 * n_c + 2 * n_v + n_e]
            rb = rc_arr[2 * n_c + 2 * n_v + n_e:]
            cost_c = 0.5 * float(np.sum(rc * rc))
            cost_v = 0.5 * float(np.sum(rv * rv))
            cost_e = 0.5 * float(np.sum(re * re))
            cost_b = 0.5 * float(np.sum(rb * rb))
            cost_c = 0.5 * float(np.sum(rc * rc))
            cost_v = 0.5 * float(np.sum(rv * rv))
            cost_e = 0.5 * float(np.sum(re * re))
            cost_b = 0.5 * float(np.sum(rb * rb))
            all_lm.append({
                'coarse_idx': int(idx),
                'theta0_deg': theta0_deg,
                'rvec': rvec_e,
                'tvec': tvec_e,
                'theta1_deg': t1,
                'theta2_deg': t2,
                'cost': cost_c + cost_v + cost_e + cost_b,  # raw 平方和, 不用 soft_l1
                'cost_softl1': float(res.cost),
                'cost_center': cost_c,
                'cost_corner': cost_v,
                'cost_edge': cost_e,
                'cost_bbox': cost_b,
            })

    if not all_lm:
        return {'rvec': None, 'tvec': None, 'theta1_deg': None, 'theta2_deg': None,
                'cost': float('inf'), 'cost_center': float('inf'),
                'cost_corner': float('inf'), 'cost_edge': float('inf'),
                'cost_bbox': float('inf'),
                'coarse': coarse, 'all_lm_results': []}

    best = min(all_lm, key=lambda r: r['cost'])
    return {
        **best,
        'coarse': coarse,
        'all_lm_results': all_lm,
    }
