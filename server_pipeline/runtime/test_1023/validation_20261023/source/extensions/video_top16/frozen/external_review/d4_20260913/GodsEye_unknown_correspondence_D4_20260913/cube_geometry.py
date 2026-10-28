"""本独立包所需的最小魔方几何定义；活动轴固定为 z。"""

from __future__ import annotations

import math

import numpy as np


HALF = 1.5

CENTERS_3D = np.array([
    [0.0, 0.0, HALF],
    [0.0, 0.0, -HALF],
    [HALF, 0.0, 0.0],
    [-HALF, 0.0, 0.0],
    [0.0, -HALF, 0.0],
    [0.0, HALF, 0.0],
], dtype=np.float64)

CORNERS_3D_BASE = np.array([
    [-HALF, -HALF, HALF],
    [-HALF, HALF, HALF],
    [HALF, -HALF, HALF],
    [HALF, HALF, HALF],
    [-HALF, -HALF, -HALF],
    [-HALF, HALF, -HALF],
    [HALF, -HALF, -HALF],
    [HALF, HALF, -HALF],
], dtype=np.float64)


def camera_matrix(
    img_w: int,
    img_h: int,
    focal_mm: float = 50.0,
    sensor_h_mm: float = 24.0,
) -> np.ndarray:
    fy = img_h * focal_mm / sensor_h_mm
    return np.array([
        [fy, 0.0, img_w / 2.0],
        [0.0, fy, img_h / 2.0],
        [0.0, 0.0, 1.0],
    ], dtype=np.float64)


def get_dynamic_corners(
    axis: str,
    theta1_deg: float,
    theta2_deg: float,
) -> np.ndarray:
    """返回与主项目一致的8个动态角点；本包只接受规范 z 活动轴。"""
    if axis != "z":
        raise ValueError("this standalone solver fixes the canonical activity axis to 'z'")
    points = CORNERS_3D_BASE.copy()
    top_angle = -math.radians(theta1_deg)
    bottom_angle = math.radians(theta2_deg)
    for indices, angle in ((slice(0, 4), top_angle), (slice(4, 8), bottom_angle)):
        c, s = math.cos(angle), math.sin(angle)
        x = points[indices, 0].copy()
        y = points[indices, 1].copy()
        points[indices, 0] = x * c - y * s
        points[indices, 1] = x * s + y * c
    return points
