"""手部遮挡分割模块

基于 MediaPipe Hands 或专用分割模型实现 BaseHandSegmenter 接口，
负责从图像中提取手部区域的二值掩码。
"""

from ..interfaces import BaseHandSegmenter
from ..types import FrameObservation


class MediaPipeHandSegmenter(BaseHandSegmenter):
    """MediaPipe 手部遮罩提取器实现

    利用 MediaPipe Hands 提取手部 landmarks，
    生成胖骨架凸包掩码，并进行安全膨胀以覆盖可能的遮挡区域。
    """

    def __init__(self, dilation_iterations: int = 3) -> None:
        """初始化分割器。

        Args:
            dilation_iterations: 掩码膨胀迭代次数，值越大安全缓冲越大。
        """
        self.dilation_iterations = dilation_iterations

    def process(self, obs: FrameObservation) -> None:
        """提取手部掩码并填充观测数据总线。

        Args:
            obs: 当前帧观测数据总线。

        Returns:
            None: 通过副作用写入 obs.hand_mask。
        """
        # TODO: 实现 MediaPipe 手部检测与掩码生成逻辑
        raise NotImplementedError("MediaPipeHandSegmenter.process 尚未实现")
