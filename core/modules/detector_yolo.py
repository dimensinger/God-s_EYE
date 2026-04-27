"""YOLO 魔方检测模块

基于 YOLO 模型实现 BaseDetector 接口，
负责从图像中检测魔方位置并提取几何关键点。
"""

from typing import Any
from ..interfaces import BaseDetector
from ..types import FrameObservation


class YOLODetector(BaseDetector):
    """YOLO 几何检测器实现

    加载预训练的 YOLO 权重，对输入图像执行前向推理，
    解析输出层以提取魔方边界框、面中心点及外角点坐标。
    """

    def __init__(self, model_path: str, conf_threshold: float = 0.5) -> None:
        """初始化检测器。

        Args:
            model_path: YOLO 模型权重文件路径 (.pt 或 .onnx)。
            conf_threshold: 置信度阈值，低于此值的检测结果将被过滤。
        """
        self.model_path = model_path
        self.conf_threshold = conf_threshold

    def process(self, obs: FrameObservation, raw_labels: Any) -> None:
        """解析 YOLO 输出并填充观测数据总线。

        Args:
            obs: 当前帧观测数据总线。
            raw_labels: YOLO 原始推理输出。

        Returns:
            None: 通过副作用写入 obs.cube_bbox, obs.centers_2d, obs.corners_2d。
        """
        # TODO: 实现 YOLO 前向推理与坐标转换逻辑
        raise NotImplementedError("YOLODetector.process 尚未实现")
