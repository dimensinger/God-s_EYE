"""几何姿态解算模块

基于 OpenCV PnP 算法实现 BaseGeometrySolver 接口，
负责剔除受遮挡角点、执行亚像素吸附并解算魔方 6DOF 姿态。
"""

import math
from typing import Optional

import cv2
import numpy as np

from ..interfaces import BaseGeometrySolver
from ..types import FrameObservation
from ..utils import refine_cube_mask
from .geometry_pnp import solve_pose_v1

def _generate_cube_symmetries():
    axes = [
        np.array([1, 0, 0], dtype=np.float64), np.array([-1, 0, 0], dtype=np.float64),
        np.array([0, 1, 0], dtype=np.float64), np.array([0, -1, 0], dtype=np.float64),
        np.array([0, 0, 1], dtype=np.float64), np.array([0, 0, -1], dtype=np.float64)
    ]
    syms = []
    for x in axes:
        for y in axes:
            if abs(np.dot(x, y)) < 1e-6:
                z = np.cross(x, y)
                R = np.column_stack((x, y, z))
                if np.linalg.det(R) > 0.9:
                    syms.append(R)
    return syms

CUBE_SYMMETRIES = _generate_cube_symmetries()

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
        
        self.prev_R = None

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

    def _apply_temporal_tracking(self, rvec_curr: np.ndarray) -> np.ndarray:
        if self.prev_R is None:
            self.prev_R, _ = cv2.Rodrigues(rvec_curr)
            return rvec_curr

        R_curr, _ = cv2.Rodrigues(rvec_curr)
        best_R = R_curr
        min_dist = float('inf')

        for R_sym in CUBE_SYMMETRIES:
            R_test = R_curr @ R_sym
            R_diff = self.prev_R.T @ R_test
            trace = np.trace(R_diff)
            trace = np.clip(trace, -1.0, 3.0)
            theta = np.arccos((trace - 1.0) / 2.0)

            if theta < min_dist:
                min_dist = theta
                best_R = R_test

        self.prev_R = best_R
        rvec_new, _ = cv2.Rodrigues(best_R)
        return rvec_new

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

        # 使用原版 solve_pose_v1
        if obs.centers_2d is not None and len(obs.centers_2d) >= 2:
            sol = solve_pose_v1(
                obs.centers_2d,
                obs.corners_2d,
                hough_segs.astype(np.float64) if len(hough_segs) > 0 else None,
                hough_buckets if len(hough_buckets) > 0 else None,
                obs.cube_bbox,
                self.K,
                n_candidates=self.n_candidates,
                top_k=self.top_k,
                w_center=self.w_center,
                w_corner=self.w_corner,
                w_bbox=self.w_bbox,
                max_nfev=self.max_nfev
            )
        else:
            sol = {"rvec": None, "tvec": None, "theta1_deg": None, "theta2_deg": None}

        if sol["rvec"] is not None:
            tracked_rvec = self._apply_temporal_tracking(sol["rvec"])
            obs.rvec = tracked_rvec
            obs.tvec = sol["tvec"]
            obs.axis = sol.get("axis", "z")
            obs.theta1_deg = sol["theta1_deg"]
            obs.theta2_deg = sol["theta2_deg"]
            if "reprojection_error" in sol:
                obs.reprojection_error = sol["reprojection_error"]
            elif "score" in sol: # Some solver versions might return score as error
                obs.reprojection_error = sol["score"]
