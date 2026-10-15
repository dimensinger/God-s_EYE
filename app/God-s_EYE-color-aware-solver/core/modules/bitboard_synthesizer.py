"""Module D: 颜色提取与位板合成.

两阶段自适应采色策略 (model→picture):
    Stage 1  per-facelet 主色:
        1. backface culling (~27/54)
        2. 投影 facelet 四边形, 与 cube_mask 取交集, 内缩 1px 避网格线
        3. 在交集像素内做 k-means k=2, 直接取面积最大的一簇 (无 palette 预过滤)
        4. 主色 = 最大簇 Lab 中位数; 同时记录参与估计的像素索引 (供可视化)

    Stage 2  跨 facelet 自适应聚类:
        5. 对所有可见 facelet 主色做 k=6 聚类 (WCA 标准 Lab 作初始中心),
           中位数更新 → 学到当前光照下的 6 个颜色中心
        6. 6×6 Hungarian 把学到的中心一一映射到 WCA 颜色 ID
        7. 用学到的中心做 6×9 Hungarian 给每 facelet 分配最终颜色
           (每色固定 9 个槽位约束)
        8. 合成 uint64 位板

设计取舍:
    Stage 1 不再对像素做 "距 WCA 标准色板 ≤ τ" 预过滤; 这一约束让阶段 1 在
    色温偏移强的视频里反而把整个 facelet 都丢光. 改为先无约束地采集每 facelet
    主色 (即使某些 facelet 主色离 WCA 标准色都很远, 比如夕阳下偏红的白色),
    再让 Stage 2 通过聚类自适应当前帧的色温/曝光偏移. 这样:
        - "实际白" 与 WCA 标准白偏离时, 聚类中心会跟过去, 仍能把它判为 W;
        - 9 个一色的强约束仍由 6×9 Hungarian 保证.

    Module D 不假设 face → 颜色 的固有映射. pose 给出的 face 标签 (U/R/F/D/
    L/B) 仅是 model 坐标的 ±Z/±Y/±X 几何方向, 物理 identity (白色中心所在
    面 = U …) 由调用方在拿到 colors 之后 post-hoc 推断.

颜色 ID 约定 (与 CubeStateEngine 一致):
    0=White 1=Yellow 2=Green 3=Blue 4=Red 5=Orange 7=UNKNOWN
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

from core.interfaces import BaseBitboardSynthesizer
from core.types import FrameObservation
from core.utils import (
    FACE_NORMALS,
    FACELET_TO_FACE,
    facelet_positions_with_morphology,
    facelet_uv_axes_with_morphology,
    project_facelet_polygon,
)

# ---------------------------------------------------------------------------
# 颜色常量
# ---------------------------------------------------------------------------
W, Y, G, B, R, O = 0, 1, 2, 3, 4, 5
UNKNOWN = 7

COLOR_NAMES = {
    W: 'White', Y: 'Yellow', G: 'Green',
    B: 'Blue',  R: 'Red',   O: 'Orange',
}

# 6 面中心 facelet 索引 → 该面在 model 坐标下的颜色 ID. 本模块内部不使用,
# 仅供调用方做 post-hoc face-identity 推断时参考.
CENTER_IDX_TO_COLOR: Dict[int, int] = {
    4:  W,   # +Z center
    13: R,   # +Y center
    22: G,   # +X center
    31: Y,   # -Z center
    40: O,   # -Y center
    49: B,   # -X center
}

COLOR_TO_CENTER_IDX: Dict[int, int] = {
    W: 4,  Y: 31, G: 22, B: 49, R: 13, O: 40,
}

# 聚类 / Hungarian 用的颜色顺序
COLOR_ORDER = [W, Y, G, B, R, O]


# ---------------------------------------------------------------------------
# WCA 标准 Lab 调色板
# ---------------------------------------------------------------------------

def _build_std_lab_palette() -> Dict[int, np.ndarray]:
    """从实测 BGR 生成 CIELAB 调色板.

    实测 RGB (转 BGR):
        白 223,223,232 -> 232,223,223
        黄 233,227,9   -> 9,227,233
        绿 72,165,27   -> 27,165,72
        蓝 44,90,167   -> 167,90,44
        红 207,45,42   -> 42,45,207
        橙 255,84,33   -> 33,84,255
    """
    wca_bgr = {
        W: np.array([232.0, 223.0, 223.0], dtype=np.float32),
        Y: np.array([  9.0, 227.0, 233.0], dtype=np.float32),
        G: np.array([ 27.0, 165.0,  72.0], dtype=np.float32),
        B: np.array([167.0,  90.0,  44.0], dtype=np.float32),
        R: np.array([ 42.0,  45.0, 207.0], dtype=np.float32),
        O: np.array([ 33.0,  84.0, 255.0], dtype=np.float32),
    }
    palette: Dict[int, np.ndarray] = {}
    for cid, bgr in wca_bgr.items():
        img = bgr.reshape(1, 1, 3) / 255.0
        lab = cv2.cvtColor(img, cv2.COLOR_BGR2Lab).reshape(3)
        palette[cid] = lab
    return palette


STD_LAB_PALETTE = _build_std_lab_palette()

# 加权 Lab 距离 — Step 1: L* 权重提升到 0.5 以增强红橙亮度区分
LAB_WEIGHTS = np.array([0.5, 1.0, 1.0], dtype=np.float32)
MIN_POLYGON_PIXELS = 5

# Step 2: WCA 正则化强度 (0=纯 median, 1=纯 WCA 标准)
WCA_REGULARIZATION = 0.75

# Step 4: Face-specific 先验折扣 (同面 facelet 倾向中心颜色)
FACE_BIAS = 0.85

# 面法线相机空间 Z 分量阈值: |n_cam_z| < 此值 → 视为掠射, 不采样
AREA_FRAC_OF_BBOX = 0.01   # mask∩ > frac × bbox_area 才认为面元可见


def get_lab_image(image_bgr: np.ndarray) -> np.ndarray:
    """BGR -> Standard CIELAB"""
    image_bgr_f32 = image_bgr.astype(np.float32) / 255.0
    return cv2.cvtColor(image_bgr_f32, cv2.COLOR_BGR2Lab)


# ---------------------------------------------------------------------------
# Mahalanobis 颜色置信度 (基于标注统计)
# ---------------------------------------------------------------------------

def _load_mahal_params(path: str) -> Optional[Dict[int, dict]]:
    """加载标注生成的 Mahalanobis 参数, 转换到标准 CIELAB.

    color_annotator.py 输出 OpenCV uint8 LAB (L∈[0,255], a/b∈[0,255] 偏移 128).
    本模块使用标准 CIELAB (L∈[0,100], a/b∈[-128,127]).
    转换: L' = L·100/255, a' = a-128, b' = b-128;
    inv_cov' = D⁻¹ · inv_cov · D⁻¹, D = diag(100/255, 1, 1).
    """
    if not Path(path).exists():
        return None
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    stats: Dict[int, dict] = {}
    scale = 255.0 / 100.0  # D⁻¹[0,0]
    for cid_str, st in data.items():
        cid = int(cid_str)
        L, a, b = st["center_lab"]
        center = np.array([L * 100.0 / 255.0, a - 128.0, b - 128.0], dtype=np.float32)
        inv_cov = np.array(st["inv_cov"], dtype=np.float64)
        inv_cov[0, :] *= scale
        inv_cov[:, 0] *= scale
        stats[cid] = {
            "center": center,
            "inv_cov": inv_cov.astype(np.float32),
            "radius_90": float(st["radius_90"]),
            "radius_95": float(st["radius_95"]),
        }
    return stats


def _mahal_distance(x: np.ndarray, center: np.ndarray, inv_cov: np.ndarray) -> float:
    diff = x.astype(np.float64) - center.astype(np.float64)
    return float(np.sqrt(diff @ inv_cov @ diff))


def _mahal_reliability(dist: float, r90: float, r95: float) -> float:
    """Mahalanobis 距离 → [0,1] 可靠度."""
    if dist <= r90:
        return 1.0
    if dist <= r95:
        return 0.5
    return 0.1


# ---------------------------------------------------------------------------
# K-means k=2 (单 facelet 内的二色分离)
# ---------------------------------------------------------------------------

def _kmeans2(data: np.ndarray, max_iter: int = 10) -> np.ndarray:
    """对 (N, D) 数据做 k-means k=2, 返回 labels (0/1).

    初始化: 均值 ± 0.5 标准差.
    """
    if len(data) < 2:
        return np.zeros(len(data), dtype=int)
    mean = np.mean(data, axis=0)
    std = np.std(data, axis=0) + 1e-6
    c1, c2 = mean - 0.5 * std, mean + 0.5 * std

    for _ in range(max_iter):
        d1 = np.linalg.norm(data - c1, axis=1)
        d2 = np.linalg.norm(data - c2, axis=1)
        labels = (d1 > d2).astype(int)
        mask0 = labels == 0
        mask1 = labels == 1
        if mask0.sum() == 0 or mask1.sum() == 0:
            break
        c1 = np.mean(data[mask0], axis=0)
        c2 = np.mean(data[mask1], axis=0)
    return labels


# ---------------------------------------------------------------------------
# Stage 1: 单 facelet 主色采样
# ---------------------------------------------------------------------------

def sample_facelet_masked(
    image_bgr: np.ndarray,
    image_lab: np.ndarray,
    poly_pts_2d: np.ndarray,
    cube_mask: Optional[np.ndarray],
    mahal_stats: Optional[Dict[int, dict]] = None,
) -> Tuple[np.ndarray, float, np.ndarray]:
    """Stage 1: 在 polygon ∩ cube_mask 内 k-means k=2 取最大簇主色.

    若提供 mahal_stats, 则对主色中位数计算 Mahalanobis 距离,
    confidence = 几何占比 × Mahalanobis 可靠度.

    Returns:
        color_lab: (3,) float32 主色 Lab 中位数
        confidence: float [0, 1], 综合几何占比与颜色可靠度
        sample_pixels: (n, 2) int32 (row, col) — 参与主色估计的像素位置
    """
    h, w = image_bgr.shape[:2]
    empty_px = np.zeros((0, 2), dtype=np.int32)

    # 1. polygon → 二值 mask
    mask = np.zeros((h, w), dtype=np.uint8)
    cv2.fillPoly(mask, [np.int32(poly_pts_2d)], 255)

    # 2. ∩ cube_mask (剔除手指/背景)
    if cube_mask is not None:
        mask = cv2.bitwise_and(mask, cube_mask)

    # 3. 内缩 1px 避开贴片间的黑塑料网格线
    kernel = np.ones((3, 3), np.uint8)
    eroded = cv2.erode(mask, kernel, iterations=1)

    rows, cols = np.where(eroded == 255)
    n_total = len(rows)
    if n_total < MIN_POLYGON_PIXELS:
        return np.array([50.0, 0.0, 0.0], dtype=np.float32), 0.01, empty_px

    pixels_lab = image_lab[rows, cols]  # (N, 3)

    # 4. k-means k=2, 取面积最大簇 (无 palette 预过滤)
    labels = _kmeans2(pixels_lab)
    count0 = int((labels == 0).sum())
    count1 = int((labels == 1).sum())
    dom_label = 0 if count0 >= count1 else 1
    dom_idx = np.where(labels == dom_label)[0]
    dom_pixels = pixels_lab[dom_idx]

    median_color = np.median(dom_pixels, axis=0).astype(np.float32)
    geom_conf = float(len(dom_pixels)) / float(n_total)

    # 5. Mahalanobis 颜色可靠度
    mahal_conf = 1.0
    if mahal_stats is not None:
        min_dist = float("inf")
        best_r90 = best_r95 = None
        for cid, st in mahal_stats.items():
            dist = _mahal_distance(median_color, st["center"], st["inv_cov"])
            if dist < min_dist:
                min_dist = dist
                best_r90 = st["radius_90"]
                best_r95 = st["radius_95"]
        if best_r90 is not None:
            mahal_conf = _mahal_reliability(min_dist, best_r90, best_r95)

    confidence = geom_conf * mahal_conf
    sample_pixels = np.stack([rows[dom_idx], cols[dom_idx]], axis=1).astype(np.int32)
    return median_color, confidence, sample_pixels


# ---------------------------------------------------------------------------
# Stage 2a: 跨 facelet 6-类自适应聚类 + WCA 标签化
# ---------------------------------------------------------------------------

def cluster_facelet_colors(
    facelets_lab: np.ndarray,
    vis_mask: np.ndarray,
    max_iter: int = 30,
    tol: float = 0.5,
) -> Tuple[np.ndarray, np.ndarray]:
    """对所有可见 facelet 主色做 k=6 聚类 (WCA 初始中心) + 6×6 Hungarian 标签化.

    迭代规则: 加权 Lab 最近邻分配 + 簇内中位数更新. 空簇保留 WCA 初始 Lab.

    Returns:
        learned_centers: (6, 3) float32 — 每个簇学到的 Lab 中心 (空簇 = WCA 初始)
        cluster_to_color_id: (6,) int — 簇 idx → WCA 颜色 ID (W/Y/G/B/R/O)
    """
    palette_arr = np.array(
        [STD_LAB_PALETTE[cid] for cid in COLOR_ORDER], dtype=np.float32
    )
    visible_indices = np.where(vis_mask)[0]

    if len(visible_indices) == 0:
        return palette_arr.copy(), np.array(COLOR_ORDER, dtype=int)

    data = facelets_lab[visible_indices].astype(np.float32)  # (n_vis, 3)
    centers = palette_arr.copy()

    for _ in range(max_iter):
        diffs = data[:, None, :] - centers[None, :, :]            # (n_vis, 6, 3)
        dists_sq = np.sum((diffs * LAB_WEIGHTS) ** 2, axis=2)     # (n_vis, 6)
        labels = np.argmin(dists_sq, axis=1)

        new_centers = centers.copy()
        for c in range(6):
            sel = labels == c
            if sel.sum() > 0:
                median_color = np.median(data[sel], axis=0)
                # Step 2: WCA 正则 — 中心向标准色板回归, 防小样本跑飞
                new_centers[c] = (
                    WCA_REGULARIZATION * median_color
                    + (1.0 - WCA_REGULARIZATION) * palette_arr[c]
                )

        if np.max(np.abs(new_centers - centers)) < tol:
            centers = new_centers
            break
        centers = new_centers

    # 6×6 Hungarian: 学到的中心 → WCA 颜色 ID (加权 Lab 距离²)
    diff = (centers[:, None, :] - palette_arr[None, :, :]) * LAB_WEIGHTS
    cost_6x6 = np.sum(diff ** 2, axis=2)                          # (6, 6)
    row_ind, col_ind = linear_sum_assignment(cost_6x6)
    cluster_to_color_id = np.empty(6, dtype=int)
    for r, c in zip(row_ind, col_ind):
        cluster_to_color_id[r] = COLOR_ORDER[c]

    return centers, cluster_to_color_id


# ---------------------------------------------------------------------------
# Step 3: 完整中心布局推断 (24 种标准旋转枚举)
# ---------------------------------------------------------------------------

# 中心 facelet 索引 → 几何面 ID (U=0, R=1, F=2, D=3, L=4, B=5)
_CENTER_IDX_TO_FACE = {4: 0, 13: 1, 22: 2, 31: 3, 40: 4, 49: 5}


def _generate_cube_rotations() -> List[Tuple[Dict[int, int], np.ndarray]]:
    """生成正六面体 24 个旋转下的 face→color 映射 及对应的 3×3 旋转矩阵 σ.

    标准布局: U=W, R=R, F=G, D=Y, L=O, B=B.
    返回 List[(rotation_dict, sigma_matrix)], sigma 为 body-frame 内部旋转.
    """
    # face 法向量 (U/R/F/D/L/B)
    fn = np.array([
        [0, 0, 1], [0, 1, 0], [1, 0, 0],
        [0, 0, -1], [0, -1, 0], [-1, 0, 0],
    ], dtype=np.float32)
    # 颜色法向量 (与标准布局一一对应 W/R/G/Y/O/B)
    cn = np.array([
        [0, 0, 1], [0, 1, 0], [1, 0, 0],
        [0, 0, -1], [0, -1, 0], [-1, 0, 0],
    ], dtype=np.float32)
    colors = np.array([W, R, G, Y, O, B], dtype=int)

    rotations: List[Tuple[Dict[int, int], np.ndarray]] = []
    seen: set = set()
    for p0 in range(3):
        for p1 in range(3):
            if p1 == p0:
                continue
            p2 = 3 - p0 - p1
            for s0 in (-1, 1):
                for s1 in (-1, 1):
                    for s2 in (-1, 1):
                        M = np.zeros((3, 3), dtype=np.float32)
                        M[0, p0] = s0
                        M[1, p1] = s1
                        M[2, p2] = s2
                        if not np.isclose(np.linalg.det(M), 1.0):
                            continue
                        valid = True
                        for j in range(3):
                            if not np.isclose(np.sum(np.abs(M[:, j])), 1.0):
                                valid = False
                                break
                        if not valid:
                            continue
                        key = tuple(M.flatten().round().astype(int).tolist())
                        if key in seen:
                            continue
                        seen.add(key)
                        layout: Dict[int, int] = {}
                        for fi in range(6):
                            rv = M @ fn[fi]
                            for ci in range(6):
                                if np.allclose(rv, cn[ci]):
                                    layout[fi] = int(colors[ci])
                                    break
                        rotations.append((layout, M.copy()))
    return rotations


ALL_ROTATIONS = _generate_cube_rotations()


def infer_layout_from_centers(
    facelets_lab: np.ndarray,
    vis_mask: np.ndarray,
    learned_centers: np.ndarray,
    cluster_to_color_id: np.ndarray,
) -> Tuple[Optional[Dict[int, int]], Optional[np.ndarray]]:
    """基于可见中心 facelet 颜色枚举 24 种标准旋转, 返回最佳 face→color 映射及对应 σ 矩阵.

    流程:
        1. 用 learned_centers 最近邻 + cluster_to_color_id 得到每个可见中心的颜色
        2. 对 24 种标准旋转, 计算 visible center 与旋转期望颜色的匹配 cost
        3. 返回 cost 最低的 (rotation_dict, sigma_matrix); 若可见中心 <2 则返回 (None, None).
    """
    center_observed: Dict[int, int] = {}
    for idx, face in _CENTER_IDX_TO_FACE.items():
        if not vis_mask[idx]:
            continue
        diff = (facelets_lab[idx] - learned_centers) * LAB_WEIGHTS
        cluster = int(np.argmin(np.sum(diff ** 2, axis=1)))
        center_observed[face] = int(cluster_to_color_id[cluster])

    if len(center_observed) < 2:
        return None, None

    best_rotation: Optional[Dict[int, int]] = None
    best_sigma: Optional[np.ndarray] = None
    best_score = float('inf')

    for rotation, sigma in ALL_ROTATIONS:
        score = 0.0
        for face, observed_color in center_observed.items():
            expected_color = rotation[face]
            if observed_color != expected_color:
                diff = (STD_LAB_PALETTE[observed_color] - STD_LAB_PALETTE[expected_color]) * LAB_WEIGHTS
                score += float(np.sum(diff ** 2))
        if score < best_score:
            best_score = score
            best_rotation = rotation
            best_sigma = sigma

    return best_rotation, best_sigma


# ---------------------------------------------------------------------------
# Stage 2b: 6×9 Hungarian 全局分配 (用学到的中心作 cost 基准)
# ---------------------------------------------------------------------------

def global_color_assignment(
    facelets_lab: np.ndarray,
    vis_mask: np.ndarray,
    confidences: Optional[np.ndarray] = None,
    mahal_stats: Optional[Dict[int, dict]] = None,
) -> Tuple[List[int], np.ndarray, np.ndarray, Optional[np.ndarray]]:
    """Stage 2: 先聚类适应光照, 再中心块约束修正 + face-bias + 6×9 Hungarian.

    mahal_stats 非空时, 对 Mahalanobis 距离唯一落在某色 r90 内的 facelet
    直接锁色, 不再参与 Hungarian 竞争. 锁色数超过 n_per_color 时保留距离最近的.

    Returns:
        assigned: list[54] — UNKNOWN=7 表示该 facelet 不可见/未采样
        learned_centers: (6, 3) — 学到的中心 (供可视化/调试)
        cluster_to_color_id: (6,) — 簇 → WCA 颜色 ID (可能经中心约束修正)
        sigma: (3,3) or None — 最佳对称旋转矩阵 (body-frame 校正)
    """
    n_per_color = 9
    assigned = [UNKNOWN] * 54
    learned_centers, cluster_to_color_id = cluster_facelet_colors(facelets_lab, vis_mask)

    visible_indices = np.where(vis_mask)[0]
    n_vis = len(visible_indices)
    if n_vis == 0:
        return assigned, learned_centers, cluster_to_color_id, None

    # Step 3: 完整中心布局推断 — 枚举 24 种标准旋转, 匹配可见中心颜色
    inferred_layout, sigma = infer_layout_from_centers(
        facelets_lab, vis_mask, learned_centers, cluster_to_color_id
    )

    # Step 4: 构建 face-specific 先验
    face_expected_color: Dict[int, int] = {}
    if inferred_layout is not None:
        face_expected_color = inferred_layout.copy()
    else:
        # 回退: 用 Hungarian 映射后的中心 facelet 颜色作为弱先验
        for idx, face in _CENTER_IDX_TO_FACE.items():
            if not vis_mask[idx]:
                continue
            diff = (facelets_lab[idx] - learned_centers) * LAB_WEIGHTS
            cluster = int(np.argmin(np.sum(diff ** 2, axis=1)))
            face_expected_color[face] = int(cluster_to_color_id[cluster])

    # Step 4.5: Mahalanobis 硬约束 — 唯一命中 r90 的 facelet 直接锁色
    locked: Dict[int, int] = {}  # facelet_idx → WCA color_id
    lock_dists: Dict[int, float] = {}  # facelet_idx → 到锁色的 Mahal 距离 (溢出时排序用)
    overflow_facelets: List[int] = []  # 被溢出挤出后直接标记 UNKNOWN

    if mahal_stats is not None:
        for fidx in visible_indices:
            lab = facelets_lab[fidx]
            in_r90: List[Tuple[int, float]] = []
            for cid, st in mahal_stats.items():
                d = _mahal_distance(lab, st["center"], st["inv_cov"])
                if d <= st["radius_90"]:
                    in_r90.append((cid, d))
            if len(in_r90) == 1:
                cid, dist = in_r90[0]
                locked[fidx] = cid
                lock_dists[fidx] = dist

        # 溢出处理: 同色被锁 facelet 超过 n_per_color 时, 保留距离最近的,
        # 被挤出的直接标记为 UNKNOWN (不再送回 Hungarian 错分到其他色)
        locked_by_color: Dict[int, List[Tuple[int, float]]] = {c: [] for c in range(6)}
        for fidx, cid in locked.items():
            locked_by_color[cid].append((fidx, lock_dists[fidx]))
        for cid in range(6):
            if len(locked_by_color[cid]) > n_per_color:
                locked_by_color[cid].sort(key=lambda x: x[1])
                for fidx, _ in locked_by_color[cid][n_per_color:]:
                    del locked[fidx]
                    del lock_dists[fidx]
                    overflow_facelets.append(fidx)

    # 分离锁定 / 未锁定 / 溢出 facelet
    unlocked_indices = [int(i) for i in visible_indices
                        if i not in locked and i not in overflow_facelets]
    n_unlocked = len(unlocked_indices)

    # 每色已被锁定的槽位数
    locked_slot_count = np.zeros(6, dtype=int)
    for cid in locked.values():
        locked_slot_count[cid] += 1

    # 对未锁定 facelet 构建匈牙利代价矩阵
    if n_unlocked > 0:
        cost_matrix = np.zeros((n_unlocked, 6), dtype=np.float64)
        for i, fidx in enumerate(unlocked_indices):
            conf = 1.0
            if confidences is not None and len(confidences) > fidx:
                conf = max(float(confidences[fidx]), 0.0)
            penalty = 1.0 / (conf + 1e-5)
            diff = (facelets_lab[fidx] - learned_centers) * LAB_WEIGHTS
            costs = np.sum(diff ** 2, axis=1) * penalty

            # Face bias: 同面 facelet 轻微倾向该面中心的颜色
            face = FACELET_TO_FACE[fidx]
            if face in face_expected_color:
                expected_cid = face_expected_color[face]
                for ci, cid in enumerate(cluster_to_color_id):
                    if cid == expected_cid:
                        costs[ci] *= FACE_BIAS
                        break

            cost_matrix[i] = costs

        # 扩展: 每色剩余槽位 = n_per_color - locked_slot_count[cid]
        col_segments = []
        col_color_map: List[int] = []
        for ci in range(6):
            cid = int(cluster_to_color_id[ci])
            remaining = int(n_per_color - locked_slot_count[cid])
            if remaining > 0:
                col_segments.append(np.tile(cost_matrix[:, ci:ci + 1], (1, remaining)))
                col_color_map.extend([cid] * remaining)

        if col_segments:
            expanded = np.concatenate(col_segments, axis=1)
            row_ind, col_ind = linear_sum_assignment(expanded)
            for r, c in zip(row_ind, col_ind):
                fidx = unlocked_indices[r]
                assigned[fidx] = col_color_map[c]

    # 锁定的 facelet 直接赋值
    for fidx, cid in locked.items():
        assigned[fidx] = cid

    # 溢出 facelet → UNKNOWN
    for fidx in overflow_facelets:
        assigned[fidx] = UNKNOWN

    return assigned, learned_centers, cluster_to_color_id, sigma


# ---------------------------------------------------------------------------
# 位板构建
# ---------------------------------------------------------------------------

def build_bitboard(colors: List[int], theta1_deg: float, theta2_deg: float) -> Dict:
    """将 54 色数组编码为 3×uint64 位板 + thetas.

    state_1: facelets 0-20  (63 bit = 21×3)
    state_2: facelets 21-41 (63 bit)
    state_3: facelets 42-53 (36 bit)
    thetas:  [θ₁, θ₂, 0, 0, 0, 0] (度)
    """
    state_1 = state_2 = state_3 = 0

    def _set(reg: int, index: int, color: int) -> int:
        shift = index * 3
        bits = (color & 0b111) << shift
        mask = ~(0b111 << shift)
        return (reg & mask) | bits

    for i, c in enumerate(colors):
        if i <= 20:
            state_1 = _set(state_1, i, c)
        elif i <= 41:
            state_2 = _set(state_2, i - 21, c)
        else:
            state_3 = _set(state_3, i - 42, c)

    thetas = [0.0] * 6
    thetas[0] = float(theta1_deg)
    thetas[1] = float(theta2_deg)
    return {
        'state_1': state_1, 'state_2': state_2, 'state_3': state_3,
        'thetas': thetas,
    }


# ---------------------------------------------------------------------------
# Module D 实现
# ---------------------------------------------------------------------------

class BitboardSynthesizer(BaseBitboardSynthesizer):
    """两阶段自适应采色 + 位板合成."""

    def __init__(
        self,
        K: np.ndarray,
        axis: str = 'z',
        color_stats_path: Optional[str] = None,
    ) -> None:
        self.K = K.astype(np.float64)
        self.axis = axis
        self.mahal_stats = _load_mahal_params(color_stats_path) if color_stats_path else None
        if self.mahal_stats is not None:
            print(f"[BitboardSynthesizer] Loaded Mahalanobis stats for {len(self.mahal_stats)} colors.")

    def process(self, obs: FrameObservation) -> None:
        if obs.rvec is None or obs.tvec is None:
            return
        if obs.theta1_deg is None or obs.theta2_deg is None:
            return

        rvec, tvec = obs.rvec, obs.tvec
        theta1, theta2 = obs.theta1_deg, obs.theta2_deg
        image_bgr = obs.image_bgr
        cube_mask = obs.cube_mask
        cube_bbox = obs.cube_bbox

        # 1. 54 facelet 3D 位置与局部轴 (含 morphology)
        axis = obs.axis or self.axis
        positions = facelet_positions_with_morphology(axis, theta1, theta2)
        uv_axes = facelet_uv_axes_with_morphology(axis, theta1, theta2)

        def _run_sampling(rvec_in: np.ndarray, tvec_in: np.ndarray):
            """返回 (colors, facelets_lab, final_vis_mask, confidences, facelet_sample_pixels,
                       learned_centers, cluster_to_color_id, sigma)."""
            R_in, _ = cv2.Rodrigues(rvec_in)
            bbox_area = float(cube_bbox[2] * cube_bbox[3]) if cube_bbox is not None else 1.0
            vis_mask = np.zeros(54, dtype=bool)
            for i in range(54):
                face = FACELET_TO_FACE[i]
                n_cam = R_in @ FACE_NORMALS[face]
                p_cam = R_in @ positions[i] + tvec_in.reshape(3)
                v_dir = -p_cam / np.linalg.norm(p_cam)
                eff_nz = float(np.dot(n_cam, v_dir))
                if eff_nz > 0:
                    vis_mask[i] = True

            polys: List[Optional[np.ndarray]] = [None] * 54
            for i in range(54):
                if not vis_mask[i]:
                    continue
                polys[i] = project_facelet_polygon(
                    positions[i], uv_axes[i, 0], uv_axes[i, 1],
                    rvec_in, tvec_in, self.K,
                )

            h, w = image_bgr.shape[:2]
            img_lab = get_lab_image(image_bgr)
            flab = np.zeros((54, 3), dtype=np.float32)
            confs = np.zeros(54, dtype=np.float32)
            vmask = np.zeros(54, dtype=bool)
            sample_px: List[Optional[np.ndarray]] = [None] * 54

            for i in range(54):
                if not vis_mask[i] or polys[i] is None:
                    continue
                poly = polys[i]
                if cube_mask is not None:
                    poly_mask = np.zeros((h, w), dtype=np.uint8)
                    cv2.fillPoly(poly_mask, [np.int32(poly)], 255)
                    poly_area = cv2.countNonZero(poly_mask)
                    if poly_area == 0:
                        continue
                    inter = cv2.bitwise_and(poly_mask, cube_mask)
                    inter_area = cv2.countNonZero(inter)
                    if inter_area < 0.15 * poly_area:
                        continue
                    if inter_area < AREA_FRAC_OF_BBOX * bbox_area:
                        continue
                    cx = int(np.mean(poly[:, 0]))
                    cy = int(np.mean(poly[:, 1]))
                    if not (0 <= cx < w and 0 <= cy < h and cube_mask[cy, cx] > 0):
                        continue

                color, conf, spx = sample_facelet_masked(
                    image_bgr, img_lab, poly, cube_mask,
                    mahal_stats=self.mahal_stats,
                )
                flab[i] = color
                confs[i] = conf
                vmask[i] = True
                sample_px[i] = spx

            final_vis = vis_mask & vmask
            colors_out, learned, c2id, sigma_out = global_color_assignment(
                flab, final_vis, confs, mahal_stats=self.mahal_stats,
            )
            return colors_out, flab, final_vis, confs, sample_px, learned, c2id, sigma_out, polys

        # ---- 只做一次采样: 原始 rvec 投影到图像，采样颜色 ----
        (colors, facelets_lab, final_vis_mask, confidences,
         facelet_sample_pixels, learned_centers, cluster_to_color_id, sigma, polys) = _run_sampling(
            rvec, tvec
        )

        # ---- 计算每面元可靠性指标 ----
        facelet_mahal_dist = np.full(54, np.inf, dtype=np.float32)
        facelet_locked = np.zeros(54, dtype=bool)
        facelet_r90_mask = np.zeros(54, dtype=np.uint8)  # bitmask: bit cid = 落在颜色cid的r90内

        if self.mahal_stats is not None:
            for i in range(54):
                cid = colors[i]
                if cid == UNKNOWN or not final_vis_mask[i]:
                    continue
                lab = facelets_lab[i]
                # 到分配颜色的马氏距离
                st = self.mahal_stats.get(cid)
                if st is not None:
                    d = float(np.sqrt(max(0, (lab - st["center"]).T @ st["inv_cov"] @ (lab - st["center"]))))
                    facelet_mahal_dist[i] = d
                # r90 位图 + 锁定判定
                hits = 0
                for c, s in self.mahal_stats.items():
                    dd = float(np.sqrt(max(0, (lab - s["center"]).T @ s["inv_cov"] @ (lab - s["center"]))))
                    if dd <= s["radius_90"]:
                        hits += 1
                        facelet_r90_mask[i] |= (1 << c)
                facelet_locked[i] = (hits == 1 and facelet_mahal_dist[i] < np.inf)

        # ---- 根据 sigma 把 body-frame 颜色与置信度映射到 physical-face 顺序 ----
        confidences_physical = confidences.copy()
        final_vis_mask_physical = final_vis_mask.copy()
        facelet_mahal_dist_physical = facelet_mahal_dist.copy()
        facelet_locked_physical = facelet_locked.copy()
        if sigma is not None:
            print(f"  [Sigma] Using body-frame mapping sigma=\n{sigma.round(2)}")
            fn = np.array([
                [0, 0, 1], [0, 1, 0], [1, 0, 0],
                [0, 0, -1], [0, -1, 0], [-1, 0, 0],
            ], dtype=np.float32)
            body_to_phys = {}
            for phys_fi in range(6):
                rv = sigma @ fn[phys_fi]
                for body_fi in range(6):
                    if np.allclose(rv, fn[body_fi]):
                        body_to_phys[body_fi] = phys_fi
                        break
            colors_physical = [UNKNOWN] * 54
            confidences_physical = np.zeros_like(confidences)
            final_vis_mask_physical = np.zeros_like(final_vis_mask)
            facelet_mahal_dist_physical = np.full_like(facelet_mahal_dist, np.inf)
            facelet_locked_physical = np.zeros_like(facelet_locked)
            for body_fi in range(6):
                phys_fi = body_to_phys.get(body_fi, body_fi)
                for j in range(9):
                    body_idx = body_fi * 9 + j
                    phys_idx = phys_fi * 9 + j
                    colors_physical[phys_idx] = colors[body_idx]
                    confidences_physical[phys_idx] = confidences[body_idx]
                    final_vis_mask_physical[phys_idx] = final_vis_mask[body_idx]
                    facelet_mahal_dist_physical[phys_idx] = facelet_mahal_dist[body_idx]
                    facelet_locked_physical[phys_idx] = facelet_locked[body_idx]
        else:
            colors_physical = colors.copy()

        # ---- 调试输出 ----
        print(f"  [Stage2] Learned centers (Lab):")
        for ci in range(6):
            cid = cluster_to_color_id[ci]
            print(f"    Cluster {ci} -> {COLOR_NAMES[cid]}({cid}): "
                  f"L={learned_centers[ci][0]:.1f} a={learned_centers[ci][1]:.1f} b={learned_centers[ci][2]:.1f}")
        center_colors = {}
        for idx, face in _CENTER_IDX_TO_FACE.items():
            if not final_vis_mask[idx]:
                continue
            diff = (facelets_lab[idx] - learned_centers) * LAB_WEIGHTS
            cluster = int(np.argmin(np.sum(diff ** 2, axis=1)))
            center_colors[idx] = int(cluster_to_color_id[cluster])
        print(f"  [Stage2] Visible center colors: {center_colors}")
        color_counts = {cid: 0 for cid in COLOR_ORDER}
        for c in colors:
            if c in color_counts:
                color_counts[c] += 1
        print(f"  [Stage2] Color counts: {color_counts}")
        print(f"  [Stage2] Cluster->Color: {cluster_to_color_id.tolist()}")

        # 6. 输出
        # colors_array 保持 body-frame 顺序 (供可视化投影使用),
        # cube_state 使用映射后的 physical-face 顺序.
        obs.colors_array = colors
        obs.colors_physical_array = colors_physical
        obs.sigma_found = (sigma is not None)
        obs.cube_state = build_bitboard(colors_physical, theta1, theta2)
        obs.facelet_sample_pixels = facelet_sample_pixels
        obs.facelet_lab = facelets_lab
        obs.facelet_confidences = confidences
        obs.facelet_vis_mask = final_vis_mask
        obs.facelet_mahal_dist = facelet_mahal_dist
        obs.facelet_locked = facelet_locked
        obs.facelet_r90_mask = facelet_r90_mask
        obs.facelet_physical_confidences = confidences_physical
        obs.facelet_physical_vis_mask = final_vis_mask_physical
        obs.facelet_physical_mahal_dist = facelet_mahal_dist_physical
        obs.facelet_physical_locked = facelet_locked_physical

        # ---- 保存调试文件 ----
        self.save_debug_files(
            obs, polys, facelets_lab, colors, facelet_sample_pixels,
            confidences, facelet_locked
        )

    def save_debug_files(
        self,
        obs,
        polys: List[Optional[np.ndarray]],
        flab: np.ndarray,
        colors: List[int],
        sample_px: List[Optional[np.ndarray]],
        confidences: np.ndarray,
        locked: np.ndarray,
    ) -> None:
        import csv

        debug_dir = Path("debug")
        debug_dir.mkdir(parents=True, exist_ok=True)

        image_bgr = obs.image_bgr
        h, w = image_bgr.shape[:2]

        # 1. debug_roi_overlay.png
        overlay = image_bgr.copy()
        draw_colors = {
            0: (255, 255, 255),  # White
            1: (0, 255, 255),    # Yellow
            2: (0, 255, 0),      # Green
            3: (255, 0, 0),      # Blue
            4: (0, 0, 255),      # Red
            5: (0, 165, 255),    # Orange
            7: (128, 128, 128),  # Unknown
        }
        
        for i in range(54):
            poly = polys[i]
            if poly is not None:
                cid = colors[i]
                color_bgr = draw_colors.get(cid, (128, 128, 128))
                cv2.polylines(overlay, [np.int32(poly)], isClosed=True, color=color_bgr, thickness=2)
                cx = int(np.mean(poly[:, 0]))
                cy = int(np.mean(poly[:, 1]))
                label = f"{i}:{COLOR_NAMES.get(cid, 'U')[0]}"
                if locked[i]:
                    label += "*"
                cv2.putText(overlay, label, (cx - 15, cy + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 0), 2, cv2.LINE_AA)
                cv2.putText(overlay, label, (cx - 15, cy + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1, cv2.LINE_AA)

        cv2.imwrite(str(debug_dir / "debug_roi_overlay.png"), overlay)
        cv2.imwrite(str(debug_dir / f"frame_{obs.frame_id}_roi_overlay.png"), overlay)

        # 2. debug_facelet_samples.png
        grid_img = np.zeros((9 * 40, 6 * 40, 3), dtype=np.uint8)
        for i in range(54):
            face_idx = i // 9
            slot_idx = i % 9
            y0 = slot_idx * 40 + 5
            y1 = y0 + 30
            x0 = face_idx * 40 + 5
            x1 = x0 + 30
            
            poly = polys[i]
            spx = sample_px[i]
            patch = np.zeros((30, 30, 3), dtype=np.uint8)
            if poly is not None and spx is not None and len(spx) > 0:
                px_y0, px_x0 = np.min(spx, axis=0)
                px_y1, px_x1 = np.max(spx, axis=0)
                if px_y1 > px_y0 and px_x1 > px_x0:
                    crop = image_bgr[px_y0:px_y1+1, px_x0:px_x1+1]
                    if crop.size > 0:
                        patch = cv2.resize(crop, (30, 30))
            grid_img[y0:y1, x0:x1] = patch
            cv2.putText(grid_img, str(i), (x0, y0 - 1), cv2.FONT_HERSHEY_SIMPLEX, 0.25, (180, 180, 180), 1, cv2.LINE_AA)

        cv2.imwrite(str(debug_dir / "debug_facelet_samples.png"), grid_img)
        cv2.imwrite(str(debug_dir / f"frame_{obs.frame_id}_facelet_samples.png"), grid_img)

        # 3. debug_lab_values.csv
        csv_rows = []
        csv_rows.append([
            "facelet_idx", "face", "slot", "visible", 
            "bgr_b", "bgr_g", "bgr_r", 
            "lab_l", "lab_a", "lab_b", 
            "sample_area_pixels", "confidence", "locked", "assigned_color"
        ])
        
        face_names = ['U', 'R', 'F', 'D', 'L', 'B']
        for i in range(54):
            face_idx = i // 9
            slot_idx = i % 9
            face_name = face_names[face_idx]
            is_vis = (polys[i] is not None and sample_px[i] is not None and len(sample_px[i]) > 0)
            bgr_b = bgr_g = bgr_r = 0.0
            lab_l = lab_a = lab_b = 0.0
            area = 0
            conf = float(confidences[i])
            is_locked = bool(locked[i])
            assigned_name = COLOR_NAMES.get(colors[i], "Unknown")
            
            if is_vis:
                spx = sample_px[i]
                area = len(spx)
                pixels_bgr = image_bgr[spx[:, 0], spx[:, 1]]
                median_bgr = np.median(pixels_bgr, axis=0)
                bgr_b, bgr_g, bgr_r = float(median_bgr[0]), float(median_bgr[1]), float(median_bgr[2])
                lval = flab[i]
                lab_l, lab_a, lab_b = float(lval[0]), float(lval[1]), float(lval[2])
                
            csv_rows.append([
                i, face_name, slot_idx, int(is_vis),
                f"{bgr_b:.2f}", f"{bgr_g:.2f}", f"{bgr_r:.2f}",
                f"{lab_l:.2f}", f"{lab_a:.2f}", f"{lab_b:.2f}",
                area, f"{conf:.4f}", int(is_locked), assigned_name
            ])
            
        with open(debug_dir / "debug_lab_values.csv", "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerows(csv_rows)
        with open(debug_dir / f"frame_{obs.frame_id}_lab_values.csv", "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerows(csv_rows)

        # 4. debug_distance_table.csv
        dist_rows = []
        dist_rows.append([
            "facelet_idx", "face", "slot",
            "dist_White", "dist_Yellow", "dist_Green", "dist_Blue", "dist_Red", "dist_Orange",
            "assigned_color", "assigned_dist"
        ])
        
        for i in range(54):
            face_idx = i // 9
            slot_idx = i % 9
            face_name = face_names[face_idx]
            row = [i, face_name, slot_idx]
            
            if polys[i] is not None and self.mahal_stats is not None:
                lab = flab[i]
                dists = {}
                for cid, st in self.mahal_stats.items():
                    d = _mahal_distance(lab, st["center"], st["inv_cov"])
                    dists[cid] = d
                assigned_cid = colors[i]
                assigned_dist = dists.get(assigned_cid, 999.0)
                assigned_name = COLOR_NAMES.get(assigned_cid, "Unknown")
                
                row.extend([
                    f"{dists.get(0, 999.0):.4f}",
                    f"{dists.get(1, 999.0):.4f}",
                    f"{dists.get(2, 999.0):.4f}",
                    f"{dists.get(3, 999.0):.4f}",
                    f"{dists.get(4, 999.0):.4f}",
                    f"{dists.get(5, 999.0):.4f}",
                    assigned_name,
                    f"{assigned_dist:.4f}"
                ])
            else:
                row.extend(["", "", "", "", "", "", "Unknown", ""])
            dist_rows.append(row)
            
        with open(debug_dir / "debug_distance_table.csv", "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerows(dist_rows)
        with open(debug_dir / f"frame_{obs.frame_id}_distance_table.csv", "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerows(dist_rows)
