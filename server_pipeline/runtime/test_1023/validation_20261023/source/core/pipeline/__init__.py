"""生产管线的数据契约与 A→B→C→D 编排。"""

from core.pipeline.interfaces import (
    BaseBitboardSynthesizer,
    BaseDetector,
    BaseGeometrySolver,
    BaseHandSegmenter,
)
from core.pipeline.observation import FrameObservation
from core.pipeline.orchestrator import PerceptionPipeline

__all__ = [
    "FrameObservation",
    "BaseDetector",
    "BaseHandSegmenter",
    "BaseGeometrySolver",
    "BaseBitboardSynthesizer",
    "PerceptionPipeline",
]
