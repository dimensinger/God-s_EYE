"""感知管线主循环 (Perception Pipeline)

负责串联各个算法模块，按固定顺序处理每一帧图像：
    Detector → HandSegmenter → GeometrySolver → BitboardSynthesizer
"""

from typing import List
from .types import FrameObservation
from .interfaces import (
    BaseDetector,
    BaseHandSegmenter,
    BaseGeometrySolver,
)
from .modules.relation_tracker import MultiFaceRelationTracker
from .modules.grid_sampler import StickerGridSampler


class PerceptionPipeline:
    """魔方视觉感知管线

    将各个独立的算法模块按数据依赖顺序编排为一个完整的处理管线。
    每一帧的图像流经以下阶段：
        1. YOLO 检测 → 2. 手部遮罩分割 → 3. PnP 姿态解算 → 4. 颜色提取与位板合成

    Attributes:
        detector: 魔方几何检测模块实例。
        hand_segmenter: 手部遮挡分割模块实例。
        quality_selector: 帧质量评价模块实例。
        relation_tracker: 多面关系追踪模块实例。
        geometry_solver: 姿态解算模块实例。
        grid_sampler: 颜色采样模块实例。
    """

    def __init__(
        self,
        detector: BaseDetector,
        hand_segmenter: BaseHandSegmenter,
        quality_selector,
        relation_tracker: MultiFaceRelationTracker,
        geometry_solver: BaseGeometrySolver,
        grid_sampler: StickerGridSampler,
    ) -> None:
        self.detector = detector
        self.hand_segmenter = hand_segmenter
        self.quality_selector = quality_selector
        self.relation_tracker = relation_tracker
        self.geometry_solver = geometry_solver
        self.grid_sampler = grid_sampler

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
        
        # Determine frame quality
        # Pass a default high bbox conf if YOLO found a bbox since raw_labels handling might vary
        bbox_conf = 1.0 if obs.cube_bbox is not None else 0.0
        # If the detector can supply bbox confidence directly, we should ideally use that.
        self.quality_selector.process(obs, bbox_conf=bbox_conf)

        # Only run heavy geometry solver on A or B grade frames
        if obs.grade in ("A", "B"):
            self.geometry_solver.process(obs)
            self.relation_tracker.process(obs)
            
            # Milestone 4: Sample visible sticker colors without making final assignments
            self.grid_sampler.process(obs)
            
        return obs
