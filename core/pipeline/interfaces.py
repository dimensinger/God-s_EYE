from abc import ABC, abstractmethod
from typing import Any
from .observation import FrameObservation


class BaseDetector(ABC):
    """Module A: 魔方几何感知基类

    职责：解析 AI 模型（YOLO）的输出，将归一化坐标转换为
    绝对像素坐标，并填充到 FrameObservation 的对应字段。

    实现者需覆盖 process 方法，完成从原始模型输出到结构化
    几何数据的转换。
    """

    @abstractmethod
    def process(self, obs: FrameObservation, raw_labels: Any) -> None:
        """解析 AI 模型输出，转化为绝对像素坐标并填充 obs。

        Args:
            obs: 当前帧的观测数据总线，方法应直接修改其字段。
            raw_labels: 模型原始输出，格式由具体实现决定。

        Returns:
            None: 结果通过副作用写入 obs.cube_bbox, obs.centers_2d, obs.corners_2d。
        """
        pass


class BaseHandSegmenter(ABC):
    """Module B: 遮挡物(手部)分割基类

    职责：从图像中提取手部区域的胖骨架遮罩，执行形态学安全膨胀，
    并将结果填充到 FrameObservation.hand_mask。

    该掩码后续将被几何解算模块用于剔除受遮挡影响的角点。
    """

    @abstractmethod
    def process(self, obs: FrameObservation) -> None:
        """提取手部掩码，执行安全膨胀后填充 obs.hand_mask。

        Args:
            obs: 当前帧的观测数据总线，需读取 image_bgr/image_gray，
                 并写入 hand_mask。

        Returns:
            None: 结果通过副作用写入 obs.hand_mask。
        """
        pass


class BaseGeometrySolver(ABC):
    """Module C: 几何与姿态解算基类

    职责：依据 hand_mask 剔除受遮挡威胁的角点，在 image_gray 上
    执行亚像素级角点吸附（cornerSubPix），随后通过 PnP 算法
    解算魔方的 6DOF 姿态，填充旋转向量与平移向量。
    """

    @abstractmethod
    def process(self, obs: FrameObservation) -> None:
        """依据 hand_mask 剔除危险角点，执行亚像素吸附与 PnP 解算，填充 rvec 与 tvec。

        Args:
            obs: 当前帧的观测数据总线，需读取 corners_2d, hand_mask, image_gray，
                 并写入 refined_corners, rvec, tvec。

        Returns:
            None: 结果通过副作用写入 obs.refined_corners, obs.rvec, obs.tvec。
        """
        pass


class BaseBitboardSynthesizer(ABC):
    """Module D: 颜色提取与位板合成基类

    职责：基于已解算的姿态（rvec, tvec），投影 3D ROI 到图像平面，
    在排除手部遮挡的纯净区域内进行颜色采样。通过匈牙利算法（或
    等效全局分配策略）将采样颜色映射到标准六色，最终合成三份
    uint64 位板（state_1, state_2, state_3）及转角信息 thetas。
    """

    @abstractmethod
    def process(self, obs: FrameObservation) -> None:
        """生成纯净魔方掩码，投影 3D ROI 提取颜色，执行全局分配，组装 cube_state。

        Args:
            obs: 当前帧的观测数据总线，需读取 rvec, tvec, image_bgr, hand_mask，
                 并写入 colors_array, cube_state。

        Returns:
            None: 结果通过副作用写入 obs.colors_array 与 obs.cube_state。
        """
        pass
