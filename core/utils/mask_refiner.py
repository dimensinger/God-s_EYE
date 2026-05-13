"""cube_mask 精修: bbox 内维纳降噪 + 基于局部方差的条件膨胀。

动机:
    YOLO-seg 给出的 `obs.cube_mask` 经常略小于真实魔方,
    YOLO 检出的角点会有相当一部分落在 mask 外 (实测 batch/015
    中 5 张样张共 18 个角点, 仅 7 个在原 mask 内, 命中率 39%)。
    因此 Module C / D 在用 cube_mask 做遮挡过滤前需要先膨胀,
    但简单 cv2.dilate 会把手指吸进来。

方案:
    1. 在 cube_bbox 内做维纳滤波抑制噪声 (魔方贴片间黑缝是边缘
       而非噪声, 维纳能保留)
    2. 在原 mask 外围一圈 ring 内, 仅当局部 BGR 方差 > 阈值时
       并入 mask (魔方贴片间黑缝 + 多色拼接 → 高方差; 手指肌肤
       平滑 → 低方差)

实测 (batch/015 5 张样张):
    - 原 cube_mask: 角点命中 7/18 (38.9%)
    - 本工具精修后: 角点命中 17/18 (94.4%)

不包含的能力 (有意为之):
    - **blur 门控**: 运动模糊帧的方差膨胀会乱涨, 但本工具暂不内置
      门控, 由调用方根据上层策略决定 (例如 C 模块的帧级置信度)
    - **保颜色膨胀 (LAB 最近邻)**: 试过, 但 cube_mask 内偶尔混入
      手指像素会自毒化最近邻表, 已弃用
"""

from __future__ import annotations

from typing import Optional, Tuple

import cv2
import numpy as np
from scipy.signal import wiener


# --- 默认超参 (在 batch/015 上经验调出, 与 test_mask_grow_wiener.py 一致) ---
DEFAULT_WIENER_KSIZE = 5
DEFAULT_RING_RADIUS = 24
DEFAULT_VAR_KSIZE = 9
DEFAULT_VAR_THRESHOLD = 200.0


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


def refine_cube_mask(
    image_bgr: np.ndarray,
    cube_mask: np.ndarray,
    cube_bbox: Optional[Tuple[int, int, int, int]] = None,
    *,
    wiener_ksize: int = DEFAULT_WIENER_KSIZE,
    ring_radius: int = DEFAULT_RING_RADIUS,
    var_ksize: int = DEFAULT_VAR_KSIZE,
    var_threshold: float = DEFAULT_VAR_THRESHOLD,
    return_debug: bool = False,
):
    """对 YOLO-seg 输出的 cube_mask 做维纳+方差膨胀, 返回紧贴真实边缘的 mask。

    Args:
        image_bgr: 原始 BGR 图像, shape (H, W, 3), dtype uint8。
        cube_mask: YOLO-seg 输出的二值 mask, shape (H, W), uint8, 255=魔方。
        cube_bbox: YOLO 检测的魔方 bbox (x, y, w, h)。若为 None 则对全图做维纳滤波。
        wiener_ksize: 维纳滤波窗口 (奇数), 默认 5。
        ring_radius: 候选膨胀环宽度 (px), 默认 24, 决定最大允许扩张量。
        var_ksize: 局部方差窗口, 默认 9。
        var_threshold: BGR 三通道方差和阈值, 默认 200。低于此值视为平滑区 (手指肉色) 不并入。
        return_debug: 若 True 则返回 (refined_mask, debug_dict), 用于可视化。

    Returns:
        refined_mask: shape (H, W), uint8, 255=精修后的魔方区域。
        若 return_debug=True, 返回 (refined_mask, {"filtered_bgr", "ring", "var_map"}).
    """
    filtered_bgr = _wiener_filter_bbox(image_bgr, cube_bbox, wiener_ksize)
    var_map = _local_variance(filtered_bgr, var_ksize)
    ring = _compute_ring(cube_mask, ring_radius)
    growable = (ring > 0) & (var_map > var_threshold)
    refined = cube_mask.copy()
    refined[growable] = 255

    if return_debug:
        return refined, {
            "filtered_bgr": filtered_bgr,
            "ring": ring,
            "var_map": var_map,
        }
    return refined
