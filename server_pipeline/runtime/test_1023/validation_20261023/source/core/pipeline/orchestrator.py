"""感知管线主循环 (Perception Pipeline)

负责串联各个算法模块，按固定顺序处理每一帧图像：
    Detector → HandSegmenter → GeometrySolver → BitboardSynthesizer
"""

from typing import List
from .observation import FrameObservation
from .interfaces import (
    BaseDetector,
    BaseHandSegmenter,
    BaseGeometrySolver,
    BaseBitboardSynthesizer,
)


class PerceptionPipeline:
    """魔方视觉感知管线

    将各个独立的算法模块按数据依赖顺序编排为一个完整的处理管线。
    每一帧的图像流经以下阶段：
        1. 关键点检测 → 2. 表面分割 → 3. Top16姿态与可靠性 → 4. 颜色提取与位板合成

    Attributes:
        detector: 魔方几何检测模块实例。
        hand_segmenter: 手部遮挡分割模块实例。
        geometry_solver: 姿态解算模块实例。
        synthesizer: 颜色提取与位板合成模块实例。
    """

    def __init__(
        self,
        detector: BaseDetector,
        hand_segmenter: BaseHandSegmenter,
        geometry_solver: BaseGeometrySolver,
        synthesizer: BaseBitboardSynthesizer,
    ) -> None:
        self.detector = detector
        self.hand_segmenter = hand_segmenter
        self.geometry_solver = geometry_solver
        self.synthesizer = synthesizer

    def process_frame(self, obs: FrameObservation, raw_labels=None) -> FrameObservation:
        """处理单帧观测数据。

        按照预设顺序依次调用各模块的 process 方法，
        每个模块直接修改 obs 对象的对应字段。

        Args:
            obs: 包含 frame_id, image_bgr, image_gray 的观测数据总线。
            raw_labels: 可选的原始模型输出，传递给 detector。

        Returns:
            处理完成后的 obs 对象（同一实例，带副作用修改）。
        """
        self.detector.process(obs, raw_labels)
        self.hand_segmenter.process(obs)
        self.geometry_solver.process(obs)
        if obs.pose_reliability is not None and not obs.pose_reliability['reliable']:
            return obs
        self.synthesizer.process(obs)
        return obs
