"""几何姿态解算模块

基于 OpenCV PnP 算法实现 BaseGeometrySolver 接口，
负责剔除受遮挡角点、执行亚像素吸附并解算魔方 6DOF 姿态。
"""

import numpy as np
from ..interfaces import BaseGeometrySolver
from ..types import FrameObservation


class PnPGeometrySolver(BaseGeometrySolver):
    """PnP 姿态解算器实现

    使用已标定的相机内参和魔方的 3D 角点模型，
    通过 solvePnP 或 solvePnPRansac 解算旋转和平移向量。
    """

    def __init__(
        self,
        camera_matrix: np.ndarray,
        dist_coeffs: np.ndarray,
        cube_points_3d: np.ndarray,
    ) -> None:
        """初始化解算器。

        Args:
            camera_matrix: 相机内参矩阵, shape (3, 3)。
            dist_coeffs: 畸变系数向量。
            cube_points_3d: 魔方的 3D 角点坐标, shape (8, 3) 或兼容形状。
        """
        self.camera_matrix = camera_matrix
        self.dist_coeffs = dist_coeffs
        self.cube_points_3d = cube_points_3d

    def process(self, obs: FrameObservation) -> None:
        """执行亚像素角点吸附与 PnP 解算，填充观测数据总线。

        Args:
            obs: 当前帧观测数据总线。

        Returns:
            None: 通过副作用写入 obs.refined_corners, obs.rvec, obs.tvec。
        """
        # TODO: 实现角点精修、遮挡剔除与 PnP 解算逻辑
        raise NotImplementedError("PnPGeometrySolver.process 尚未实现")
