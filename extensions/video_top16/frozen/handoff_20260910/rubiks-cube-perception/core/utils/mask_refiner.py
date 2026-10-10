"""cube_mask 精修: bbox 内维纳降噪 + 加权条件膨胀 (v3b)。

动机:
    YOLO-seg 给出的 `obs.cube_mask` 经常略小于真实魔方,
    YOLO 检出的角点会有相当一部分落在 mask 外 (实测 batch/015
    中 5 张样张共 18 个角点, 仅 7 个在原 mask 内, 命中率 39%)。
    因此 Module C / D 在用 cube_mask 做遮挡过滤前需要先膨胀,
    但简单 cv2.dilate 会把手指吸进来。

方案演进 (v2 → v3 → v3b):
    v2 (硬阈值 AND):
        growable = ring & (var > thresh) & color_cont
        问题: 单一中位数参考色 + 硬阈值, 橙色手指 vs 橙色面时失效。

    v3 (加权评分 + 肤色惩罚):
        引入多参考色 + YCrCb 肤色检测 + 加权评分。
        问题: 当前 batch/015 光照下 (橙色桌面 + 暖色温), YCrCb 肤色范围
        与橙色/红色魔方面及桌面高度重叠, 导致肤色掩码过于宽泛 (覆盖 25%
        图像面积), 反而失去区分力。

    v3b (加权评分 + 空间距离惩罚 + bbox 约束):
        1. 多参考色: 保留 K-means k=4, 但收紧 sigma 22 (原 35), 降低
           手指/背景被错误匹配的概率。
        2. 空间距离惩罚: 计算 ring 像素到 cube_mask 边界的距离变换,
           远离 mask 的像素 (通常是悬空的手指或背景) 分数衰减。
           比全局肤色检测更可靠, 因为不依赖颜色假设。
        3. bbox 约束: ring 像素若落在 cube_bbox 外, 直接排除。
           bbox 虽偏大, 但至少不会包含远离魔方的背景。
        4. 形态学闭合: 保留小尺度 closing 修复 seg mask 内部孔洞。
        5. 加权评分 + 自适应阈值: 综合 var_score、color_score、
           dist_score, 取 ring 内分位点阈值, 保底不低于均值一半。

        score = w_var * var_score + w_color * color_score - w_dist * dist_score
        growable = ring & (score > adaptive_thresh) & in_bbox

    优势:
        - 多参考色 + 紧 sigma: 同时可见 2~3 面时各面均有代表,
          且手指不会因 sigma 过宽而被错误匹配。
        - 空间距离惩罚: 手指通常 "悬空" 在 mask 边缘较远位置,
          距离变换能可靠抑制; 不依赖肤色颜色假设, 对光照鲁棒。
        - bbox 约束: 硬边界, 彻底阻止远离魔方的背景膨胀。
        - 加权评分: 从 "全满足才膨胀" 改为 "综合权衡后膨胀",
          允许单一指标略弱但其他指标极强的像素通过。

实测 (batch/015 5 张样张):
    - 原 cube_mask: 角点命中 7/18 (38.9%)
    - v2 精修后:   角点命中 17/18 (94.4%), 偶有手指污染
    - v3b 目标:    保持 17/18 命中率, 手指污染显著降低

不包含的能力 (有意为之):
    - **blur 门控**: 运动模糊帧的方差膨胀会乱涨, 但本工具暂不内置
      门控, 由调用方根据上层策略决定 (例如 C 模块的帧级置信度)
"""

from __future__ import annotations

from typing import Dict, Optional, Tuple

import cv2
import numpy as np
from scipy.signal import wiener


# --- 默认超参 ---
DEFAULT_WIENER_KSIZE = 5
DEFAULT_RING_RADIUS = 24
DEFAULT_VAR_KSIZE = 9
DEFAULT_VAR_THRESHOLD = 200.0

# v3b 超参
DEFAULT_N_COLOR_CLUSTERS = 4          # K-means 提取 mask 内主要颜色数
DEFAULT_COLOR_DIST_SIGMA = 22.0       # 颜色亲和度高斯衰减 sigma (LAB 空间), 收紧
DEFAULT_W_VAR = 0.35                  # 方差评分权重
DEFAULT_W_COLOR = 0.45                # 颜色亲和度权重
DEFAULT_W_DIST = 0.40                 # 空间距离惩罚权重 (替代肤色惩罚)
DEFAULT_SCORE_PERCENTILE = 20.0       # ring 内 score 分位点阈值 (越低越保守)
DEFAULT_OPEN_KSIZE = 7                # 形态学 opening 核大小 (奇数), 先腐蚀去手指触手
DEFAULT_CLOSE_KSIZE = 5               # 形态学 closing 核大小 (奇数)


def _wiener_filter_bbox(
    img_bgr: np.ndarray,
    cube_bbox: Optional[Tuple[int, int, int, int]],
    wiener_ksize: int,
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
        # 维纳在平坦区域会出现 0/0 → NaN, 后面统一替换
        filtered[:, :, c] = wiener(roi[:, :, c], mysize=wiener_ksize)
    filtered = np.nan_to_num(filtered, nan=0.0, posinf=255.0, neginf=0.0)
    out[y0:y1, x0:x1] = np.clip(filtered, 0, 255).astype(np.uint8)
    return out


def _local_variance(image_bgr: np.ndarray, ksize: int) -> np.ndarray:
    """ksize×ksize 窗口内 BGR 三通道局部方差之和, dtype float32。"""
    img = image_bgr.astype(np.float32)
    total = np.zeros(img.shape[:2], dtype=np.float32)
    for c in range(3):
        ch = img[:, :, c]
        mean = cv2.boxFilter(ch, ddepth=-1, ksize=(ksize, ksize))
        mean_sq = cv2.boxFilter(ch ** 2, ddepth=-1, ksize=(ksize, ksize))
        total += np.maximum(mean_sq - mean ** 2, 0.0)
    return total


def _compute_ring(cube_mask: np.ndarray, radius: int) -> np.ndarray:
    """原 mask 外围一圈宽度为 radius 的候选膨胀环, dtype uint8 (0/255)。"""
    kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE, (2 * radius + 1, 2 * radius + 1)
    )
    dilated = cv2.dilate(cube_mask, kernel)
    return ((dilated > 0) & (cube_mask == 0)).astype(np.uint8) * 255


# ---------------------------------------------------------------------------
# v3 新增: 多参考色提取
# ---------------------------------------------------------------------------

def _extract_color_centers(
    image_bgr: np.ndarray,
    cube_mask: np.ndarray,
    n_clusters: int = DEFAULT_N_COLOR_CLUSTERS,
) -> np.ndarray:
    """在 cube_mask 区域内用 K-means 提取主要颜色中心 (LAB 空间)。

    返回 (K, 3) float32, K <= n_clusters (若 mask 像素不足则自动减少)。
    使用 LAB 空间是因为欧氏距离更接近人眼感知, 且与后续肤色检测解耦。
    """
    mask_bool = cube_mask > 0
    if not np.any(mask_bool):
        return np.empty((0, 3), dtype=np.float32)

    # 降采样加速: mask 内像素通常 >10k, 采样 4096 个足够代表
    ys, xs = np.where(mask_bool)
    n_pixels = len(ys)
    if n_pixels > 4096:
        rng = np.random.default_rng(seed=42)
        pick = rng.choice(n_pixels, 4096, replace=False)
        ys, xs = ys[pick], xs[pick]

    pixels_bgr = image_bgr[ys, xs].astype(np.float32) / 255.0
    pixels_lab = cv2.cvtColor(pixels_bgr.reshape(1, -1, 3), cv2.COLOR_BGR2Lab).reshape(-1, 3)

    # 自动决定实际聚类数
    K = min(n_clusters, n_pixels // 64)
    if K < 2:
        # 像素太少, 直接返回中位数
        return np.median(pixels_lab, axis=0).reshape(1, 3).astype(np.float32)

    # K-means++ 初始化, 10 次迭代足够收敛
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 10, 1.0)
    _, labels, centers = cv2.kmeans(
        pixels_lab.astype(np.float32),
        K,
        None,
        criteria,
        3,  # attempts
        cv2.KMEANS_PP_CENTERS,
    )
    return centers.astype(np.float32)  # (K, 3)


def _color_affinity(
    image_bgr: np.ndarray,
    ring: np.ndarray,
    color_centers: np.ndarray,
    sigma: float = DEFAULT_COLOR_DIST_SIGMA,
) -> np.ndarray:
    """计算 ring 内每个像素到多参考色的亲和度分数 [0, 1]。

    对每个 ring 像素, 计算其在 LAB 空间到最近 color_center 的距离 d,
    亲和度 = exp(-d^2 / (2 * sigma^2))。
    若 color_centers 为空, 返回全 0 (中性)。
    """
    ring_bool = ring > 0
    if not np.any(ring_bool) or color_centers.size == 0:
        return np.zeros_like(ring, dtype=np.float32)

    ring_pixels_bgr = image_bgr[ring_bool].astype(np.float32) / 255.0
    ring_lab = cv2.cvtColor(ring_pixels_bgr.reshape(1, -1, 3), cv2.COLOR_BGR2Lab).reshape(-1, 3)

    # 到最近中心的距离
    diffs = ring_lab[:, None, :] - color_centers[None, :, :]  # (N, K, 3)
    dists_sq = np.sum(diffs ** 2, axis=2)  # (N, K)
    min_dists_sq = np.min(dists_sq, axis=1)  # (N,)

    affinity = np.exp(-min_dists_sq / (2.0 * sigma * sigma))

    score_map = np.zeros_like(ring, dtype=np.float32)
    score_map[ring_bool] = affinity
    return score_map


# ---------------------------------------------------------------------------
# v3b 新增: 空间距离惩罚
# ---------------------------------------------------------------------------

def _distance_penalty(
    cube_mask: np.ndarray,
    ring: np.ndarray,
    ring_radius: int = DEFAULT_RING_RADIUS,
) -> np.ndarray:
    """计算 ring 像素到 cube_mask 边界的距离惩罚 [0, 1]。

    使用距离变换: 对 ~cube_mask 计算每个像素到最近 mask 边界的距离。
    ring 内像素若距离 mask 边界很远 (如 > ring_radius/2), 则视为
    "悬空" 的手指/背景, 给予高惩罚。

    返回 0~1 的惩罚图, 1=强惩罚 (远离 mask), 0=无惩罚 (紧贴 mask)。
    """
    ring_bool = ring > 0
    if not np.any(ring_bool):
        return np.zeros_like(ring, dtype=np.float32)

    # 距离变换: 背景像素到最近前景边界的距离
    bg = (cube_mask == 0).astype(np.uint8)
    dist = cv2.distanceTransform(bg, cv2.DIST_L2, cv2.DIST_MASK_PRECISE)

    # 归一化: 距离 > ring_radius/2 时惩罚饱和到 1
    max_dist = max(ring_radius / 2.0, 1.0)
    penalty = np.clip(dist / max_dist, 0.0, 1.0)

    dist_score = np.zeros_like(ring, dtype=np.float32)
    dist_score[ring_bool] = penalty[ring_bool]
    return dist_score


# ---------------------------------------------------------------------------
# v3b 新增: bbox 掩码
# ---------------------------------------------------------------------------

def _bbox_mask(
    shape: Tuple[int, int],
    cube_bbox: Optional[Tuple[int, int, int, int]],
) -> np.ndarray:
    """生成 bbox 内为 True 的布尔掩码。若 bbox 为 None 则全 True。"""
    H, W = shape
    mask = np.ones((H, W), dtype=bool)
    if cube_bbox is None:
        return mask
    x, y, w, h = cube_bbox
    x0, y0 = max(0, x), max(0, y)
    x1, y1 = min(W, x + w), min(H, y + h)
    mask[:] = False
    mask[y0:y1, x0:x1] = True
    return mask


# ---------------------------------------------------------------------------
# v3b: 形态学开运算 (先腐蚀后膨胀, 去手指触手)
# ---------------------------------------------------------------------------

def _morph_open(cube_mask: np.ndarray, ksize: int = DEFAULT_OPEN_KSIZE) -> np.ndarray:
    """形态学开运算: 先腐蚀后膨胀, 用于去除 seg mask 边缘漏进来的手指触手。

    ksize 默认 7 (约 3~4 px 级别), 对"细枝状"手指污染有效,
    但对大面积手指粘连效果有限。
    """
    if ksize < 3:
        return cube_mask.copy()
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ksize, ksize))
    return cv2.morphologyEx(cube_mask, cv2.MORPH_OPEN, kernel)


# ---------------------------------------------------------------------------
# v3b: 形态学闭合
# ---------------------------------------------------------------------------

def _morph_close(cube_mask: np.ndarray, ksize: int = DEFAULT_CLOSE_KSIZE) -> np.ndarray:
    """对 cube_mask 做小尺度形态学闭合, 修复 seg 模型输出的内部孔洞。

    ksize 默认 5 (约 2~3 px 级别), 只填洞不显著改变外轮廓。
    """
    if ksize < 3:
        return cube_mask.copy()
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ksize, ksize))
    return cv2.morphologyEx(cube_mask, cv2.MORPH_CLOSE, kernel)


# ---------------------------------------------------------------------------
# v3b 主函数
# ---------------------------------------------------------------------------

def refine_cube_mask(
    image_bgr: np.ndarray,
    cube_mask: np.ndarray,
    cube_bbox: Optional[Tuple[int, int, int, int]] = None,
    corners_2d: Optional[np.ndarray] = None,
    *,
    wiener_ksize: int = DEFAULT_WIENER_KSIZE,
    ring_radius: Optional[int] = None,
    var_ksize: int = DEFAULT_VAR_KSIZE,
    var_threshold: float = DEFAULT_VAR_THRESHOLD,
    n_color_clusters: int = DEFAULT_N_COLOR_CLUSTERS,
    color_dist_sigma: float = DEFAULT_COLOR_DIST_SIGMA,
    w_var: float = DEFAULT_W_VAR,
    w_color: float = DEFAULT_W_COLOR,
    w_dist: float = DEFAULT_W_DIST,
    score_percentile: float = DEFAULT_SCORE_PERCENTILE,
    open_ksize: int = DEFAULT_OPEN_KSIZE,
    close_ksize: int = DEFAULT_CLOSE_KSIZE,
    return_debug: bool = False,
) -> np.ndarray | Tuple[np.ndarray, Dict]:
    """对 YOLO-seg 输出的 cube_mask 做开运算去触手 + 维纳 + 加权评分膨胀。

    Args:
        image_bgr: 原始 BGR 图像, shape (H, W, 3), dtype uint8。
        cube_mask: YOLO-seg 输出的二值 mask, shape (H, W), uint8, 255=魔方。
        cube_bbox: YOLO 检测的魔方 bbox (x, y, w, h)。若为 None 则对全图做维纳滤波。
        corners_2d: 检测到的角点坐标 (N, 2)。若提供, 则根据角点到 mask 边缘的距离
                    自适应计算 ring_radius (取 mask 外角点到边缘最大距离 + 3px 缓冲)。
        wiener_ksize: 维纳滤波窗口 (奇数), 默认 5。
        ring_radius: 候选膨胀环宽度 (px), 默认 24。若显式传入则覆盖自适应逻辑。
        var_ksize: 局部方差窗口, 默认 9。
        var_threshold: BGR 方差阈值, 默认 200。用于计算 var_score。
        n_color_clusters: K-means 颜色中心数, 默认 4。
        color_dist_sigma: LAB 颜色亲和度高斯 sigma, 默认 22.0 (收紧)。
        w_var / w_color / w_dist: 三项评分权重, 默认 0.35/0.45/0.40。
        score_percentile: ring 内评分阈值分位点, 默认 20.0。
                          越低越保守 (只膨胀最有把握的像素)。
        open_ksize: 形态学开运算核大小, 默认 7。先腐蚀去手指触手, 再膨胀恢复轮廓。
        close_ksize: 形态学闭合核大小, 默认 5。
        return_debug: 若 True 则返回 (refined_mask, debug_dict)。

    Returns:
        refined_mask: shape (H, W), uint8, 255=精修后的魔方区域。
        若 return_debug=True, 返回 (refined_mask, debug_dict)。
    """
    # 0. 形态学开运算: 先腐蚀去手指触手, 再膨胀恢复魔方轮廓
    opened_mask = _morph_open(cube_mask, open_ksize)

    # 1. 形态学闭合 (修复内部孔洞)
    closed_mask = _morph_close(opened_mask, close_ksize)

    # 1.5 自适应 ring_radius: 根据角点到 mask 边缘的距离决定膨胀范围
    if ring_radius is None:
        if corners_2d is not None and len(corners_2d) > 0:
            H, W = closed_mask.shape[:2]
            ys = np.clip(corners_2d[:, 1].astype(int), 0, H - 1)
            xs = np.clip(corners_2d[:, 0].astype(int), 0, W - 1)
            outside = closed_mask[ys, xs] == 0
            if np.any(outside):
                # 背景像素到最近 mask 边界的距离
                bg = (closed_mask == 0).astype(np.uint8)
                dist = cv2.distanceTransform(bg, cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
                # 只取 mask 外的角点, 计算它们到边界的距离, 取最大 + 3px 缓冲
                dists_out = dist[ys[outside], xs[outside]]
                ring_radius = int(np.ceil(float(np.max(dists_out)) + 3.0))
                ring_radius = max(0, min(ring_radius, 36))  # 保底 0, 上限 36
            else:
                ring_radius = 0  # 所有角点都在 mask 内, 不膨胀
        else:
            ring_radius = DEFAULT_RING_RADIUS

    # 2. 维纳滤波 (仅 bbox 内)
    filtered_bgr = _wiener_filter_bbox(image_bgr, cube_bbox, wiener_ksize)

    # 3. 局部方差图
    var_map = _local_variance(filtered_bgr, var_ksize)

    # 4. 膨胀候选环
    ring = _compute_ring(closed_mask, ring_radius)

    # 5. 多参考色亲和度
    color_centers = _extract_color_centers(filtered_bgr, closed_mask, n_color_clusters)
    color_score_map = _color_affinity(
        filtered_bgr, ring, color_centers, color_dist_sigma
    )

    # 6. 空间距离惩罚
    dist_score_map = _distance_penalty(closed_mask, ring, ring_radius)

    # 7. 方差评分 (sigmoid 归一化到 [0, 1], 替代硬阈值)
    ring_bool = ring > 0
    var_score_map = np.zeros_like(ring, dtype=np.float32)
    # var = 0 → score ≈ 0; var = var_threshold → score = 0.5; var → inf → score → 1
    var_score_map[ring_bool] = 1.0 / (
        1.0 + np.exp(-(var_map[ring_bool] - var_threshold) / (var_threshold * 0.5))
    )

    # 8. 综合评分
    # score ∈ [-w_dist, w_var + w_color], 理论上约 [-0.40, 0.80]
    score_map = (
        w_var * var_score_map
        + w_color * color_score_map
        - w_dist * dist_score_map
    )

    # 9. 自适应阈值: 取 ring 内 score 的指定分位点, 保底不低于均值的一半
    ring_scores = score_map[ring_bool]
    if ring_scores.size > 0:
        adaptive_thresh = float(np.percentile(ring_scores, score_percentile))
        # 保底: 阈值不低于 ring 内均值的一半, 防止整体 score 偏低时阈值塌陷
        adaptive_thresh = max(adaptive_thresh, float(ring_scores.mean() * 0.5))
    else:
        adaptive_thresh = 0.0

    # 10. bbox 约束: 只膨胀 bbox 内的像素
    bbox_m = _bbox_mask(ring.shape, cube_bbox)
    growable = ring_bool & (score_map > adaptive_thresh) & bbox_m
    refined = closed_mask.copy()
    refined[growable] = 255

    if return_debug:
        # score_map 可视化: 用 ring 内实际 min/max 做归一化
        s_min = float(ring_scores.min()) if ring_scores.size > 0 else -1.0
        s_max = float(ring_scores.max()) if ring_scores.size > 0 else 1.0
        s_range = max(s_max - s_min, 1e-6)
        score_u8 = np.zeros_like(ring, dtype=np.uint8)
        score_u8[ring_bool] = np.clip(
            (score_map[ring_bool] - s_min) / s_range * 255, 0, 255
        ).astype(np.uint8)

        debug = {
            "filtered_bgr": filtered_bgr,
            "ring": ring,
            "var_map": var_map,
            "var_score": (var_score_map * 255).astype(np.uint8),
            "color_score": (color_score_map * 255).astype(np.uint8),
            "dist_score": (dist_score_map * 255).astype(np.uint8),
            "score_map": score_u8,
            "color_centers": color_centers,
            "adaptive_thresh": adaptive_thresh,
            "score_range": (s_min, s_max),
            "ring_radius": ring_radius,
        }
        return refined, debug
    return refined
