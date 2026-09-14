"""几何姿态解算模块

基于 OpenCV PnP 算法实现 BaseGeometrySolver 接口，
负责剔除受遮挡角点、执行亚像素吸附并解算魔方 6DOF 姿态。
"""

import math
from typing import Optional

import cv2
import numpy as np

from ..pipeline.interfaces import BaseGeometrySolver
from ..pipeline.observation import FrameObservation
from ..shared import refine_cube_mask, compute_unreliable_layers
from .geometry_pnp import solve_pose_v1
from .geometry_pnp_color import solve_pose_color_aware


class PnPGeometrySolver(BaseGeometrySolver):
    """PnP 姿态解算器实现

    使用已标定的相机内参和魔方的 3D 角点模型，
    通过 solvePnP 或 solvePnPRansac 解算旋转和平移向量。
    """

    def __init__(
        self,
        camera_matrix: np.ndarray,
        dist_coeffs: Optional[np.ndarray] = None,
        *,
        canny_low: int = 40,
        canny_high: int = 140,
        hough_thresh: int = 25,
        hough_max_gap: int = 12,
        min_line_frac: float = 1.0 / 8,
        n_candidates: int = 200,
        top_k: int = 12,
        max_nfev: int = 100,
        w_center: float = 0.5,
        w_corner: float = 1.0,
        w_bbox: float = 0.5,
    ) -> None:
        """初始化解算器。

        Args:
            camera_matrix: 相机内参矩阵, shape (3, 3)。
            dist_coeffs: 畸变系数向量, 可选。
            canny_low, canny_high: Canny 边缘检测阈值。
            hough_thresh, hough_max_gap: HoughLinesP 参数。
            min_line_frac: 最小线段长度占 bbox 短边的比例。
            n_candidates, top_k, max_nfev: solve_pose_v1 参数。
            w_center, w_corner, w_bbox: solve_pose_v1 权重参数。
        """
        self.K = camera_matrix
        self.dist_coeffs = dist_coeffs
        self.canny_low = canny_low
        self.canny_high = canny_high
        self.hough_thresh = hough_thresh
        self.hough_max_gap = hough_max_gap
        self.min_line_frac = min_line_frac
        self.n_candidates = n_candidates
        self.top_k = top_k
        self.max_nfev = max_nfev
        self.w_center = w_center
        self.w_corner = w_corner
        self.w_bbox = w_bbox

    def _extract_hough(
        self,
        img_bgr: np.ndarray,
        cube_mask: np.ndarray,
        cube_bbox: tuple,
        corners_2d: Optional[np.ndarray] = None,
    ) -> tuple:
        """提取 Hough 线段 (复用 end_to_end 逻辑)."""
        refined = refine_cube_mask(
            img_bgr, cube_mask, cube_bbox, corners_2d=corners_2d
        )
        gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
        masked_gray = np.where(refined > 0, gray, 0).astype(np.uint8)
        edges = cv2.Canny(masked_gray, self.canny_low, self.canny_high)
        inner = cv2.erode(
            refined, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        )
        edges[inner == 0] = 0
        x, y, w, h = cube_bbox
        min_len = max(20, int(min(w, h) * self.min_line_frac))
        lines = cv2.HoughLinesP(
            edges,
            rho=1,
            theta=np.pi / 180,
            threshold=self.hough_thresh,
            minLineLength=min_len,
            maxLineGap=self.hough_max_gap,
        )
        if lines is None:
            return (
                np.empty((0, 4), dtype=np.int32),
                np.array([], dtype=np.int32),
            )
        segs = lines.reshape(-1, 4)
        buckets = np.array(
            [
                int(
                    (math.atan2(float(s[3] - s[1]), float(s[2] - s[0])) % math.pi)
                    / (math.pi / 8)
                )
                for s in segs
            ],
            dtype=np.int32,
        )
        return segs, buckets

    def process(self, obs: FrameObservation) -> None:
        """执行亚像素角点吸附与 PnP 解算，填充观测数据总线。

        流程:
            1. 用 refine_cube_mask 修正 YOLO-seg 的 cube_mask
            2. 在修正后的 mask 内提取 Hough 线段
            3. 调用 solve_pose_v1 解算 rvec/tvec + theta1/theta2
            4. 写入 obs.rvec, obs.tvec, obs.axis, obs.theta1_deg, obs.theta2_deg

        Args:
            obs: 当前帧观测数据总线，需包含 cube_bbox, cube_mask,
                 centers_2d, corners_2d, image_bgr。
        """
        if obs.cube_bbox is None or obs.cube_mask is None:
            return

        xb, yb, wb, hb = obs.cube_bbox
        if wb <= 0 or hb <= 0 or min(wb, hb) < 10:
            return

        obs.cube_mask = refine_cube_mask(
            obs.image_bgr,
            obs.cube_mask,
            obs.cube_bbox,
            corners_2d=obs.corners_2d,
        )

        hough_segs, hough_buckets = self._extract_hough(
            obs.image_bgr,
            obs.cube_mask,
            obs.cube_bbox,
            corners_2d=obs.corners_2d,
        )

        # 选择求解器: >=2 中心点 → 有色方案, 否则失败
        if obs.centers_2d is not None and len(obs.centers_2d) >= 2:
            sol = solve_pose_color_aware(
                obs.centers_2d,
                obs.corners_2d,
                hough_segs.astype(np.float64) if len(hough_segs) > 0 else None,
                hough_buckets if len(hough_buckets) > 0 else None,
                obs.cube_bbox,
                obs.image_bgr,
                self.K,
                w_center=self.w_center,
                w_corner=self.w_corner,
                w_bbox=self.w_bbox,
                cube_mask=obs.cube_mask,
            )
        else:
            sol = {"rvec": None, "tvec": None, "theta1_deg": None, "theta2_deg": None}

        if sol["rvec"] is not None:
            obs.rvec = sol["rvec"]
            obs.tvec = sol["tvec"]
            obs.axis = sol.get("axis", "z")
            obs.theta1_deg = sol["theta1_deg"]
            obs.theta2_deg = sol["theta2_deg"]
            obs.unreliable_layers = compute_unreliable_layers(
                obs.axis, obs.rvec, obs.tvec, self.K,
                obs.corners_2d,
            )
