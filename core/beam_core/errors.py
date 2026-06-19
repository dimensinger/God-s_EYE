"""束搜索异常定义."""

from __future__ import annotations

from typing import Any, Dict, Optional


class BeamSearchError(Exception):
    """束搜索基类异常."""

    def __init__(self, message: str, context: Optional[Dict[str, Any]] = None) -> None:
        self.context = context or {}
        super().__init__(message)


class ExecutionFailedError(BeamSearchError):
    """资源超限: 活跃节点超过 MAX_BEAM_NODES 或深度超过阈值."""


class TrackingLostError(BeamSearchError):
    """追踪丢失: 所有候选得分低于置信度阈值."""


class SolutionFailedError(BeamSearchError):
    """求解失败: 最终帧无候选到达已求解状态."""
