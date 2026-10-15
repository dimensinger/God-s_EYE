import numpy as np
from dataclasses import dataclass
from typing import List, Dict, Optional, Tuple


@dataclass
class FrameObservation:
    """单帧魔方观测数据总线 (Data Bus)

    该类作为整个感知管线中所有模块共享的统一数据结构。
    各处理模块通过读取和填充本对象的字段实现数据流转，
    避免了复杂的参数传递与返回值拆解。

    Attributes:
        frame_id: 帧序号，用于日志追踪与性能分析。
        image_bgr: 原始 BGR 图像, shape (H, W, 3), dtype uint8。
        image_gray: 灰度图像, shape (H, W), dtype uint8。
        cube_bbox: YOLO 检测输出的魔方边界框 (x_min, y_min, w, h)。
        centers_2d: 检测到的面中心点像素坐标, shape (N, 2), N <= 6。
        corners_2d: 检测到的外角点像素坐标, shape (M, 2), M <= 8。
        hand_mask: 手部二值掩码, shape (H, W), dtype uint8, 255 代表手部区域。
        cube_mask: 魔方实例二值掩码, shape (H, W), dtype uint8, 255 代表魔方可见表面区域。
            由 YOLO-seg 直接产出, 已剔除手部和背景。
        refined_corners: 经亚像素吸附与遮挡剔除后的精修角点, shape (K, 2)。
        rvec: PnP 解算得到的旋转向量, shape (3, 1)。
        tvec: PnP 解算得到的平移向量, shape (3, 1)。
        colors_array: 54 个贴纸的颜色 ID 数组 (0-5 对应六色, 7 为 UNKNOWN)。
        cube_state: 包含 state_1, state_2, state_3 (uint64 位板) 与 thetas 的字典。
    """

    # --- 基础信息 ---
    frame_id: int
    image_bgr: np.ndarray      # 原始 BGR 图像, shape (H, W, 3)
    image_gray: np.ndarray     # 灰度图像, shape (H, W)

    # --- Module A: YOLO 几何感知输出 ---
    cube_bbox: Optional[Tuple[int, int, int, int]] = None  # (x_min, y_min, w, h)
    centers_2d: Optional[np.ndarray] = None                # 面中心点, shape (N, 2), N<=6
    corners_2d: Optional[np.ndarray] = None                # 外角点, shape (M, 2), M<=8

    # --- Module B: 遮挡物分割输出 ---
    hand_mask: Optional[np.ndarray] = None                 # 二值掩码, shape (H, W), uint8, 255为手部
    cube_mask: Optional[np.ndarray] = None                 # 二值掩码, shape (H, W), uint8, 255为魔方可见表面

    # --- Quality Evaluation (Offline Milestone 1 & Adaptive) ---
    sharpness: Optional[float] = None
    motion_score: Optional[float] = None                   # MSE with last accepted frame
    novelty_score: Optional[float] = None                  # Spatial diversity score
    value_score: Optional[float] = None                    # Composite score for adaptive keyframe selection
    quality_score: Optional[float] = None
    grade: Optional[str] = None                            # 'A', 'B', 'C', or 'Rejected'
    visible_face_count: Optional[int] = None               # 1, 2, or 3
    visible_center_count: Optional[int] = None
    visible_corner_count: Optional[int] = None
    quality_reason: Optional[str] = None

    # --- Module C: 姿态解算输出 ---
    refined_corners: Optional[np.ndarray] = None           # 剔除遮挡并做亚像素吸附后的角点
    rvec: Optional[np.ndarray] = None                      # 旋转向量, shape (3, 1)
    tvec: Optional[np.ndarray] = None                      # 平移向量, shape (3, 1)
    axis: Optional[str] = None                             # 旋转轴假设 'x'|'y'|'z'
    theta1_deg: Optional[float] = None                     # 正方向面层旋转角 (度)
    theta2_deg: Optional[float] = None                     # 反方向面层旋转角 (度)

    # --- Module D: 颜色提取与位板合成输出 ---
    colors_array: Optional[List[int]] = None               # length 54 的颜色ID数组 (7为UNKNOWN)
    cube_state: Optional[Dict] = None                      # 包含 state_1, state_2, state_3 与 thetas 的位板字典
    facelet_sample_pixels: Optional[List[Optional[np.ndarray]]] = None
    # ↑ length 54, 每个元素是 (n, 2) int32 数组 (row, col), 记录该 facelet
    #   主色估计实际所用的像素位置, 供可视化调试用. None 表示未采样.
    facelet_lab: Optional[np.ndarray] = None       # shape (54, 3), per-facelet Lab 值 (Stage1 输出)
    facelet_confidences: Optional[np.ndarray] = None  # shape (54,), per-facelet 置信度
    facelet_vis_mask: Optional[np.ndarray] = None  # shape (54,), bool, 最终参与 Stage2 的可见面元
    facelet_mahal_dist: Optional[np.ndarray] = None  # shape (54,), 到分配颜色的马氏距离, inf=UNKNOWN
    facelet_locked: Optional[np.ndarray] = None    # shape (54,), bool, 是否被 Mahalanobis r90 锁定
    facelet_r90_mask: Optional[np.ndarray] = None  # shape (54,), uint8 bitmask, bit cid=落在颜色cid的r90内

    # 与 cube_state 相同 physical-face 顺序的 sidecar 数据，供 APP 锁面时使用真实单格置信度。
    colors_physical_array: Optional[List[int]] = None
    facelet_physical_confidences: Optional[np.ndarray] = None
    facelet_physical_vis_mask: Optional[np.ndarray] = None
    facelet_physical_mahal_dist: Optional[np.ndarray] = None
    facelet_physical_locked: Optional[np.ndarray] = None
