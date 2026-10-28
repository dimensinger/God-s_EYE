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
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

from core.pipeline.interfaces import BaseBitboardSynthesizer
from core.pipeline.observation import FrameObservation
from core.module_d_state.classifier_red_orange import RedOrangeClassifier
from core.shared import (
    FACE_NORMALS,
    FACELET_TO_FACE,
    LAYER_FACELETS,
    facelet_outward_normals_with_morphology,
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
    """BGR uint8 → 标准 CIELAB float32 (L* 0-100, a*/b* -127~127)."""
    img_float = image_bgr.astype(np.float32) / 255.0
    return cv2.cvtColor(img_float, cv2.COLOR_BGR2Lab)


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
    cube_bbox: Optional[Tuple[int, int, int, int]] = None,
) -> Tuple[np.ndarray, float, np.ndarray, np.ndarray]:
    """Stage 1: 在 polygon ∩ cube_mask 内 k-means k=2 取最大簇主色 (RoI 裁剪版).

    若提供 cube_bbox, 则额外做 inter_area / bbox_area 面积门控.

    Returns:
        color_lab: (3,) float32 主色 Lab 中位数 (失败时 = [50,0,0])
        confidence: float [0, 1] (失败时 = 0.01)
        sample_pixels: (n, 2) int32 (row, col) — 参与主色估计的像素
        raw_mean_lab: (3,) float32 全体采样像素均值 (k-means 前, 失败时 = [50,0,0])
    """
    h, w = image_bgr.shape[:2]
    empty_px = np.zeros((0, 2), dtype=np.int32)
    fail_lab = np.array([50.0, 0.0, 0.0], dtype=np.float32)
    fail_raw = np.array([50.0, 0.0, 0.0], dtype=np.float32)

    # RoI: 多边形包围盒 + 2px margin 防 erode 边界效应
    poly_i = np.int32(poly_pts_2d)
    rx, ry, rw, rh = cv2.boundingRect(poly_i)
    rx = max(0, rx - 2)
    ry = max(0, ry - 2)
    rw = min(w - rx, rw + 4)
    rh = min(h - ry, rh + 4)
    if rw <= 0 or rh <= 0:
        return fail_lab, 0.01, empty_px, fail_raw

    poly_local = poly_i.copy()
    poly_local[:, 0] -= rx
    poly_local[:, 1] -= ry

    # 1. polygon → RoI mask
    roi_mask = np.zeros((rh, rw), dtype=np.uint8)
    cv2.fillPoly(roi_mask, [poly_local], 255)
    poly_area = cv2.countNonZero(roi_mask)
    if poly_area == 0:
        return fail_lab, 0.01, empty_px, fail_raw

    # 2. ∩ cube_mask (剔除手指/背景)
    if cube_mask is not None:
        cube_roi = cube_mask[ry:ry + rh, rx:rx + rw]
        roi_mask = cv2.bitwise_and(roi_mask, cube_roi)

    inter_area = cv2.countNonZero(roi_mask)

    # 3. 面积门控 (与改前 pre-check 等价)
    if inter_area < 0.15 * poly_area:
        return fail_lab, 0.01, empty_px, fail_raw

    if cube_bbox is not None:
        bbox_area = float(cube_bbox[2] * cube_bbox[3])
        if inter_area < AREA_FRAC_OF_BBOX * bbox_area:
            return fail_lab, 0.01, empty_px, fail_raw

    # 中心像素必须在 cube_mask 内
    cx = int(np.mean(poly_pts_2d[:, 0]))
    cy = int(np.mean(poly_pts_2d[:, 1]))
    if cube_mask is not None:
        if not (0 <= cx < w and 0 <= cy < h and cube_mask[cy, cx] > 0):
            return fail_lab, 0.01, empty_px, fail_raw

    # 4. 内缩 1px 避开贴片间网格线
    kernel = np.ones((3, 3), np.uint8)
    eroded = cv2.erode(roi_mask, kernel, iterations=1)

    rows_roi, cols_roi = np.where(eroded == 255)
    n_total = len(rows_roi)
    if n_total < MIN_POLYGON_PIXELS:
        return fail_lab, 0.01, empty_px, fail_raw

    # 还原到全图坐标
    rows = rows_roi + ry
    cols = cols_roi + rx
    pixels_lab = image_lab[rows, cols]

    # 5. k-means k=2, 取面积最大簇
    labels = _kmeans2(pixels_lab)
    count0 = int((labels == 0).sum())
    count1 = int((labels == 1).sum())
    dom_label = 0 if count0 >= count1 else 1
    dom_idx = np.where(labels == dom_label)[0]
    dom_pixels = pixels_lab[dom_idx]

    median_color = np.median(dom_pixels, axis=0).astype(np.float32)
    geom_conf = float(len(dom_pixels)) / float(n_total)

    # 6. Mahalanobis 颜色可靠度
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
    raw_mean = np.mean(pixels_lab, axis=0).astype(np.float32)
    return median_color, confidence, sample_pixels, raw_mean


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

# 非锚点颜色: Red(4) / Orange(5) 在 Lab 空间接近, 6×6 Hungarian 容易互换,
# 不能用作锚点; White/Yellow/Green/Blue 彼此分得开, 可作为可靠锚点.
_NON_ANCHOR_COLORS = {R, O}


def deduce_layout_from_anchors(
    facelets_lab: np.ndarray,
    vis_mask: np.ndarray,
    learned_centers: np.ndarray,
    cluster_to_color_id: np.ndarray,
    mahal_stats: Optional[Dict[int, dict]] = None,
) -> Tuple[Optional[Dict[int, int]], Optional[np.ndarray]]:
    """基于非红/橙锚点中心直接推算完整 6 面布局.

    2 个非对向面的法向量在正六面体群中唯一确定一个 SO(3) 旋转,
    因此只要 >=2 个 White/Yellow/Green/Blue 中心被正确识别,
    就能绕过 Lab 距离最小化直接确定 Red/Orange 的归属.

    Returns:
        (layout_dict, sigma_matrix) — 与 infer_layout_from_centers 同接口;
        锚点不足/矛盾时返回 (None, None).
    """
    # Step 1: 收集锚点 {(face_index, color_id)}
    anchors: Dict[int, int] = {}
    for idx, face in _CENTER_IDX_TO_FACE.items():
        if not vis_mask[idx]:
            continue
        diff = (facelets_lab[idx] - learned_centers) * LAB_WEIGHTS
        cluster = int(np.argmin(np.sum(diff ** 2, axis=1)))
        color_id = int(cluster_to_color_id[cluster])
        if color_id in _NON_ANCHOR_COLORS:
            continue   # Red/Orange 不信任

        # 可选: Mahalanobis 过滤
        if mahal_stats is not None and color_id in mahal_stats:
            st = mahal_stats[color_id]
            d = _mahal_distance(facelets_lab[idx], st["center"], st["inv_cov"])
            if d > st["radius_90"]:
                continue
        anchors[face] = color_id

    # Step 2: 至少需要 2 个锚点
    if len(anchors) < 2:
        return None, None

    # Step 3: 在 24 种旋转中找出全部与锚点一致的
    consistent: List[Tuple[Dict[int, int], np.ndarray]] = []
    for layout, sigma in ALL_ROTATIONS:
        if all(layout[fi] == cid for fi, cid in anchors.items()):
            consistent.append((layout, sigma))

    # Step 4: 恰好 1 个一致 → 唯一确定; 否则回退
    if len(consistent) == 1:
        return consistent[0]
    return None, None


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
# 几何-物理面一致性验证 + 24-旋转重匹配
# ---------------------------------------------------------------------------

# body frame 约定: 各几何面中心面元的固定颜色 (中心块不可移动)
_BODY_CENTER_EXPECTED: Dict[int, int] = {4: W, 13: R, 22: G, 31: Y, 40: O, 49: B}
# body[4]=+Z/U=White, body[13]=+Y/R=Red, body[22]=+X/F=Green
# body[31]=-Z/D=Yellow, body[40]=-Y/L=Orange, body[49]=-X/B=Blue

# 颜色 ID → 物理面 ID (与 geometry_pnp_color.py 保持一致)
_COLOR_TO_PHYS = {0: 0, 1: 1, 2: 2, 3: 3, 4: 5, 5: 4}
# W=0→U=0, Y=1→D=1, G=2→F=2, B=3→B=3, R=4→R=5, O=5→L=4


def check_geo_phys_consistency(colors_array: List[int]) -> Tuple[bool, List[int]]:
    """验证 colors_array 中心面元是否符合 body-frame 约定.

    Returns:
        is_consistent: True 表示所有已知中心一致
        inconsistent: 不一致的中心 body 索引列表
    """
    if colors_array is None:
        return True, []
    inconsistent = []
    for body_idx, expected in _BODY_CENTER_EXPECTED.items():
        actual = colors_array[body_idx]
        if actual != 7 and actual != expected:
            inconsistent.append(body_idx)
    return len(inconsistent) == 0, inconsistent


def find_correct_rotation_from_colors(
    colors_array: List[int],
) -> Optional[Tuple[Dict[int, int], np.ndarray]]:
    """用 colors_array 中心色直接在 24 种旋转中找匹配的正确布局.

    对每个非 UNKNOWN 的中心面元, 取其颜色作为 face→color 约束,
    然后枚举 ALL_ROTATIONS 找唯一满足全部约束的旋转.
    2 个非对位面即可唯一确定 (6×4=24).

    Returns:
        (layout, sigma) 若恰好 1 个匹配, 否则 None.
    """
    if colors_array is None:
        return None
    constraints: Dict[int, int] = {}
    for center_idx, face_idx in _CENTER_IDX_TO_FACE.items():
        c = colors_array[center_idx]
        if c != UNKNOWN:  # UNKNOWN=7
            constraints[face_idx] = int(c)
    if len(constraints) < 2:
        return None
    consistent = []
    for layout, sigma in ALL_ROTATIONS:
        if all(layout[fi] == cid for fi, cid in constraints.items()):
            consistent.append((layout, sigma))
    if len(consistent) == 1:
        return consistent[0]
    return None


def rebuild_centers_dict(
    centers_dict: Dict[int, np.ndarray],
    corrected_layout: Dict[int, int],
    rvec: np.ndarray,
    tvec: np.ndarray,
    K: np.ndarray,
) -> Dict[int, np.ndarray]:
    """用修正布局重新映射 YOLO 中心点的物理 ID.

    对每个 YOLO 2D 点, 投影 6 个物理中心到图像,
    找到最近投影, 用修正布局中该 body face 的预期颜色确定正确的物理 ID.

    Args:
        centers_dict: 原 Module C 的 {phys_id: 2D_point}
        corrected_layout: {face_idx: color_id}, 来自 find_correct_rotation_from_colors
        rvec, tvec, K: 当前姿态

    Returns:
        新的 centers_dict, 2D 点不变但物理 ID 已按修正布局更正.
    """
    from core.shared.cube_model import CENTERS_3D
    # phys_id → face_idx (body frame): 0→U=0, 1→D=3, 2→F=2, 3→B=5, 4→L=4, 5→R=1
    _phys_to_face = {0: 0, 1: 3, 2: 2, 3: 5, 4: 4, 5: 1}
    # 投影所有物理中心
    pts_3d = CENTERS_3D.reshape(-1, 3).astype(np.float64)
    proj_2d, _ = cv2.projectPoints(pts_3d, rvec, tvec, K, None)
    proj_2d = proj_2d.reshape(-1, 2)  # (6, 2), 索引=phys_id
    phys_to_2d = {i: proj_2d[i] for i in range(6)}  # phys_id → projected 2D

    new_centers_dict = {}
    _used_phys = set()
    for old_phys, pt_2d in centers_dict.items():
        # 找该 YOLO 点最近的投影物理中心
        nearest_phys = min(range(6), key=lambda i: np.linalg.norm(pt_2d - phys_to_2d[i]))
        face_idx = _phys_to_face[nearest_phys]
        expected_color = corrected_layout.get(face_idx)
        if expected_color is None:
            continue
        new_phys = _COLOR_TO_PHYS.get(expected_color)
        if new_phys is not None and new_phys not in _used_phys:
            new_centers_dict[new_phys] = pt_2d.copy()
            _used_phys.add(new_phys)
    return new_centers_dict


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

    # Step 3: 布局推断 — 锚点推算优先, 失败则回退到 Lab 距离最小化
    inferred_layout, sigma = deduce_layout_from_anchors(
        facelets_lab, vis_mask, learned_centers, cluster_to_color_id,
        mahal_stats=mahal_stats,
    )
    if inferred_layout is None:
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

    # 布局确定后, 中心块直接写死 (几何先验优先级高于 per-facelet 颜色证据)
    if inferred_layout is not None:
        for idx, face in _CENTER_IDX_TO_FACE.items():
            if vis_mask[idx] and face in face_expected_color:
                cid = face_expected_color[face]
                assigned[idx] = cid
                locked[idx] = cid
                lock_dists[idx] = 0.0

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

@dataclass
class FaceletSamples:
    """独立于分类器的逐贴纸采样结果，像素坐标为(row, col)。"""
    lab: np.ndarray
    raw_lab: np.ndarray
    confidences: np.ndarray
    valid: np.ndarray
    pixels: list
    polygons: list
    cosines: np.ndarray
    dominant_fraction: np.ndarray


def sample_observation(obs, K, *, axis_default='z', mahal_stats=None):
    """仅采样；不传统计参数时，置信度就是主色簇像素占比。"""
    axis = obs.axis or axis_default
    theta1, theta2 = obs.theta1_deg, obs.theta2_deg
    rvec_in, tvec_in = obs.rvec, obs.tvec
    image_bgr, cube_mask, cube_bbox = obs.image_bgr, obs.cube_mask, obs.cube_bbox
    positions = facelet_positions_with_morphology(axis, theta1, theta2)
    uv_axes = facelet_uv_axes_with_morphology(axis, theta1, theta2)
    R_in, _ = cv2.Rodrigues(rvec_in)

    facelet_normals = facelet_outward_normals_with_morphology(
        axis, theta1, theta2)

    # 向量化可见性检查: n_cam · (-p_cam/|p_cam|) > 0
    n_cam_all = (R_in @ facelet_normals.T).T                     # (54, 3)
    p_cam_all = (R_in @ positions.T).T + tvec_in.reshape(1, 3)   # (54, 3)
    v_dir_all = -p_cam_all / np.linalg.norm(p_cam_all, axis=1, keepdims=True)
    eff_nz_all = np.sum(n_cam_all * v_dir_all, axis=1)           # (54,)
    vis_mask = eff_nz_all > 0

    polys: List[Optional[np.ndarray]] = [None] * 54
    for i in range(54):
        if not vis_mask[i]:
            continue
        polys[i] = project_facelet_polygon(
            positions[i], uv_axes[i, 0], uv_axes[i, 1],
            rvec_in, tvec_in, K,
        )

    img_lab = get_lab_image(image_bgr)
    flab = np.zeros((54, 3), dtype=np.float32)
    confs = np.zeros(54, dtype=np.float32)
    vmask = np.zeros(54, dtype=bool)
    sample_px: List[Optional[np.ndarray]] = [None] * 54
    raw_flab = np.zeros((54, 3), dtype=np.float32)

    # 先发布采样缓冲区, 中途异常时也能诊断已经采到的面元。
    obs.facelet_lab = flab
    obs.facelet_confidences = confs
    obs.facelet_vis_mask = vmask
    obs.facelet_sample_pixels = sample_px

    for i in range(54):
        if not vis_mask[i] or polys[i] is None:
            continue
        color, conf, spx, raw_mean = sample_facelet_masked(
            image_bgr, img_lab, polys[i], cube_mask,
            mahal_stats=mahal_stats,
            cube_bbox=cube_bbox,
        )
        if conf <= 0.01:
            continue
        flab[i] = color
        confs[i] = conf
        vmask[i] = True
        sample_px[i] = spx
        raw_flab[i] = raw_mean

    fractions = confs.copy()
    if mahal_stats is not None:
        for i in np.flatnonzero(vmask):
            best = min(mahal_stats.values(), key=lambda st: _mahal_distance(flab[i], st['center'], st['inv_cov']))
            distance = _mahal_distance(flab[i], best['center'], best['inv_cov'])
            fractions[i] /= _mahal_reliability(distance, best['radius_90'], best['radius_95'])
    return FaceletSamples(flab, raw_flab, confs, vis_mask & vmask, sample_px,
                          polys, eff_nz_all, fractions)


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

    def _refine_red_orange(self, colors, facelet_sample_pixels, image_bgr,
                           final_vis_mask, facelets_lab=None):
        """对 Hungarian 分配的 R/O facelet 用 RedOrangeClassifier 逐像素复核.

        对每个被分配为 R(4)/O(5) 的可见 facelet，取出其采样像素的 BGR 值，
        逐像素分类后多数投票。若多数票与 Hungarian 分配不一致，翻转该 facelet。

        若该 facelet 离 R 和 O 两个 Mahalanobis 椭球都远 (min 距离 > FAR_THRESH)，
        说明颜色不可靠 (如高光污染)，直接标 UNKNOWN 弃权。

        """
        if not hasattr(self, '_ro_clf'):
            self._ro_clf = RedOrangeClassifier()

        FAR_THRESH = 8.0

        refined = list(colors)
        checked = 0
        flipped = 0
        abstained = 0
        minority_dropped = 0

        # R/O 少数派弃权: 若任一方 ≤1 个面元, 该方全部标 UNKNOWN
        n_R = sum(1 for c in refined if c == R)
        n_O = sum(1 for c in refined if c == O)
        if n_R <= 1 and n_O > 1:
            for i in range(54):
                if refined[i] == R:
                    refined[i] = UNKNOWN
                    final_vis_mask[i] = False
                    minority_dropped += 1
        elif n_O <= 1 and n_R > 1:
            for i in range(54):
                if refined[i] == O:
                    refined[i] = UNKNOWN
                    final_vis_mask[i] = False
                    minority_dropped += 1

        for i in range(54):
            cid = refined[i]
            if cid not in (R, O):
                continue
            if not final_vis_mask[i]:
                continue

            lab = facelets_lab[i] if facelets_lab is not None else None

            # 离两个椭球都远 → 弃权
            if self.mahal_stats is not None and lab is not None:
                d_list = []
                for c in (R, O):
                    st = self.mahal_stats.get(c)
                    if st is not None:
                        d_list.append(_mahal_distance(lab, st["center"], st["inv_cov"]))
                if d_list and min(d_list) > FAR_THRESH:
                    refined[i] = UNKNOWN
                    abstained += 1
                    if lab is not None:
                        _md_r = _mahal_distance(lab, self.mahal_stats[R]["center"], self.mahal_stats[R]["inv_cov"])
                        _md_o = _mahal_distance(lab, self.mahal_stats[O]["center"], self.mahal_stats[O]["inv_cov"])
                        _body_to_face_ab = {4:'U',13:'R',22:'F',31:'D',40:'L',49:'B'}
                        print(f"    [R/O far] body[{i:2d}] {_body_to_face_ab.get(i,'?')} "
                              f"Lab=({lab[0]:.0f},{lab[1]:.0f},{lab[2]:.0f}) "
                              f"md(R)={_md_r:.1f} md(O)={_md_o:.1f} → UNKNOWN")
                    continue

            spx = facelet_sample_pixels[i]
            if spx is None or len(spx) == 0:
                continue

            rows = spx[:, 0]
            cols = spx[:, 1]
            bgr_values = image_bgr[rows, cols]

            r_votes = 0
            o_votes = 0
            fb_count = 0
            for j in range(len(bgr_values)):
                result = self._ro_clf.classify(bgr_values[j])
                if result["label"] == "R":
                    r_votes += 1
                elif result["label"] == "O":
                    o_votes += 1
                # label=None (fuzzy zone) → skip, don't vote

            total = r_votes + o_votes
            fb_ratio = fb_count / total if total > 0 else 0
            r_ratio = r_votes / total if total > 0 else 0

            majority_r = r_ratio > 0.6
            majority_o = (o_votes / total) > 0.6 if total > 0 else False
            confident = fb_ratio <= 0.5

            hungarian_label = "R" if cid == R else "O"
            if r_votes > o_votes:
                classifier_label = "R"
            elif o_votes > r_votes:
                classifier_label = "O"
            else:
                classifier_label = None  # all pixels in fuzzy zone

            checked += 1
            action = "keep"
            if confident and classifier_label is not None and hungarian_label != classifier_label:
                if classifier_label == "R" and majority_r:
                    refined[i] = R
                    flipped += 1
                    action = "flip→R"
                elif classifier_label == "O" and majority_o:
                    refined[i] = O
                    flipped += 1
                    action = "flip→O"
            _body_to_face = {4:'U',13:'R',22:'F',31:'D',40:'L',49:'B'}
            _fi = _body_to_face.get(i, f"f{i//9}")
            _mds = ""
            if self.mahal_stats is not None and lab is not None:
                _md_r = _mahal_distance(lab, self.mahal_stats[R]["center"], self.mahal_stats[R]["inv_cov"])
                _md_o = _mahal_distance(lab, self.mahal_stats[O]["center"], self.mahal_stats[O]["inv_cov"])
                _mds = f" md(R)={_md_r:.1f} md(O)={_md_o:.1f}"
            print(f"    [{_fi}] body[{i:2d}] Lab=({lab[0]:.0f},{lab[1]:.0f},{lab[2]:.0f}){_mds}  "
                  f"H={hungarian_label}  R={r_votes} O={o_votes} (r={r_ratio:.0%})  "
                  f"clf={classifier_label}  → {action}")

        # 翻转后重检: 若翻转导致 n_R≤1 或 n_O≤1, 清理少数派
        n_R2 = sum(1 for c in refined if c == R)
        n_O2 = sum(1 for c in refined if c == O)
        if n_R2 <= 1 and n_O2 > 1:
            for i in range(54):
                if refined[i] == R:
                    refined[i] = UNKNOWN
                    final_vis_mask[i] = False
                    minority_dropped += 1
        elif n_O2 <= 1 and n_R2 > 1:
            for i in range(54):
                if refined[i] == O:
                    refined[i] = UNKNOWN
                    final_vis_mask[i] = False
                    minority_dropped += 1

        if checked > 0 or abstained > 0 or minority_dropped > 0:
            print(f"  [R/O refine] {checked} checked, {flipped} flipped, {abstained} far, {minority_dropped} minority→UNKNOWN")

        return refined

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

        samples = sample_observation(obs, self.K, axis_default=self.axis,
                                     mahal_stats=self.mahal_stats)
        facelets_lab, raw_facelets_lab = samples.lab, samples.raw_lab
        final_vis_mask, confidences = samples.valid, samples.confidences
        facelet_sample_pixels = samples.pixels
        colors, learned_centers, cluster_to_color_id, sigma = global_color_assignment(
            facelets_lab, final_vis_mask, confidences, mahal_stats=self.mahal_stats)

        obs.colors_array = colors
        obs.sigma = sigma

        # ---- R/O 精修: 用 RedOrangeClassifier 逐像素复核 Hungarian 分配 ----
        colors = self._refine_red_orange(
            colors, facelet_sample_pixels, image_bgr, final_vis_mask, facelets_lab
        )
        obs.colors_array = colors

        # ---- cos(视角) 过滤: 侧对面元采色不可靠 ----
        # R/O: cos<0.5 → 侧对太厉害, 颜色不可靠
        # W:   cos<0.3 → 白色对角度敏感, 掠射偏色
        _R_mat, _ = cv2.Rodrigues(rvec)
        _fnormals = facelet_outward_normals_with_morphology(axis, theta1, theta2)
        n_cam_all = (_R_mat @ _fnormals.T).T
        p_cam_all = (_R_mat @ positions.T).T + tvec.reshape(1, 3)
        v_dir_all = -p_cam_all / np.linalg.norm(p_cam_all, axis=1, keepdims=True)
        eff_nz_all = np.sum(n_cam_all * v_dir_all, axis=1)
        n_filtered = 0
        for _i in range(54):
            _cid = colors[_i]
            if _cid == UNKNOWN:
                continue
            _cos = float(eff_nz_all[_i])
            if _cid in (R, O) and _cos < 0.5:
                colors[_i] = UNKNOWN
                final_vis_mask[_i] = False
                n_filtered += 1
            elif _cid == W and _cos < 0.3:
                colors[_i] = UNKNOWN
                final_vis_mask[_i] = False
                n_filtered += 1
        if n_filtered > 0:
            print(f"  [cos-filter] {n_filtered} facelets → UNKNOWN (R/O cos<0.5, W cos<0.3)")

        # ---- 层角点覆盖过滤: 若某一层无任何角点约束, 其面元颜色不可靠 ----
        if obs.unreliable_layers:
            for layer_name in obs.unreliable_layers:
                for fi in LAYER_FACELETS[layer_name]:
                    if colors[fi] != UNKNOWN:
                        colors[fi] = UNKNOWN
                        final_vis_mask[fi] = False

        # ---- 白平衡过滤: White 面元若色度偏移过大 → 反光/过曝 ----
        # 同时检查主导簇中位数和全体像素原始均值, 防止 k-means 把反光分到少数簇
        _WHITE_A_MAX = 12.0
        _WHITE_B_MAX = 12.0
        n_white_glare = 0
        for i in range(54):
            if colors[i] != W or not final_vis_mask[i]:
                continue
            lab_dom = facelets_lab[i]
            lab_raw = raw_facelets_lab[i]
            if (abs(lab_dom[1]) > _WHITE_A_MAX or abs(lab_dom[2]) > _WHITE_B_MAX or
                    abs(lab_raw[1]) > _WHITE_A_MAX or abs(lab_raw[2]) > _WHITE_B_MAX):
                colors[i] = UNKNOWN
                final_vis_mask[i] = False
                n_white_glare += 1
        if n_white_glare > 0:
            print(f"  [white-glare] {n_white_glare} White facelets → UNKNOWN (|a*|>{_WHITE_A_MAX:.0f} or |b*|>{_WHITE_B_MAX:.0f})")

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

        # ---- 根据 sigma 把 body-frame 颜色映射到 physical-face 顺序 ----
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
            for body_fi in range(6):
                phys_fi = body_to_phys.get(body_fi, body_fi)
                for j in range(9):
                    colors_physical[phys_fi * 9 + j] = colors[body_fi * 9 + j]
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

        # 存储中间结果供诊断脚本使用
        self.last_learned_centers = learned_centers
        self.last_cluster_to_color = cluster_to_color_id
        self.last_facelets_lab = facelets_lab
        self.last_vis_mask = final_vis_mask

        # 6. 输出
        # colors_array 保持 body-frame 顺序 (供可视化投影使用),
        # cube_state 使用映射后的 physical-face 顺序.
        obs.colors_array = colors
        obs.sigma = sigma
        obs.cube_state = build_bitboard(colors_physical, theta1, theta2)
        obs.facelet_sample_pixels = facelet_sample_pixels
        obs.facelet_lab = facelets_lab
        obs.facelet_confidences = confidences
        obs.facelet_vis_mask = final_vis_mask
        obs.facelet_mahal_dist = facelet_mahal_dist
        obs.facelet_locked = facelet_locked
        obs.facelet_r90_mask = facelet_r90_mask
