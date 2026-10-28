"""束搜索魔方状态追踪包。

包初始化保持轻量；具体实现按属性首次访问时加载。这样导入
``core.temporal.beam_core.solver`` 不会隐式加载视频、姿态和可视化依赖。
"""

from __future__ import annotations

from importlib import import_module
from typing import Dict, Tuple


_EXPORTS: Dict[str, Tuple[str, str]] = {
    "BeamNode": ("core.temporal.beam_core.beam_node", "BeamNode"),
    "BeamSearchResult": ("core.temporal.beam_core.beam_node", "BeamSearchResult"),
    "BeamSearchError": ("core.temporal.beam_core.errors", "BeamSearchError"),
    "ExecutionFailedError": ("core.temporal.beam_core.errors", "ExecutionFailedError"),
    "TrackingLostError": ("core.temporal.beam_core.errors", "TrackingLostError"),
    "SolutionFailedError": ("core.temporal.beam_core.errors", "SolutionFailedError"),
    "ALL_ACTIONS_19": ("core.temporal.beam_core.action_space", "ALL_ACTIONS_19"),
    "resolve_slice_moves": ("core.temporal.beam_core.action_space", "resolve_slice_moves"),
    "expand_states_19": ("core.temporal.beam_core.action_space", "expand_states_19"),
    "ALL_ACTIONS": ("core.temporal.beam_core.beam_search", "ALL_ACTIONS"),
    "expand_states": ("core.temporal.beam_core.beam_search", "expand_states"),
    "score_state": ("core.temporal.beam_core.beam_search", "score_state"),
    "normalize_pose": ("core.temporal.beam_core.beam_search", "normalize_pose"),
    "compute_visible_facelets": ("core.temporal.beam_core.beam_search", "compute_visible_facelets"),
    "compute_score_threshold": ("core.temporal.beam_core.beam_search", "compute_score_threshold"),
    "align_observed_to_standard": ("core.temporal.beam_core.beam_search", "align_observed_to_standard"),
    "swap_d_rows": ("core.temporal.beam_core.beam_search", "swap_d_rows"),
    "is_frame_reliable": ("core.temporal.beam_core.beam_search", "is_frame_reliable"),
    "has_observation_contradiction": ("core.temporal.beam_core.beam_search", "has_observation_contradiction"),
    "expand_multi_step": ("core.temporal.beam_core.beam_search", "expand_multi_step"),
    "build_output_queues": ("core.temporal.beam_core.beam_search", "build_output_queues"),
    "handle_fallback": ("core.temporal.beam_core.beam_search", "handle_fallback"),
    "run_beam_search": ("core.temporal.beam_core.beam_search", "run_beam_search"),
    "run_beam_search_adaptive": ("core.temporal.beam_core.beam_search", "run_beam_search_adaptive"),
    "PipelineRunner": ("core.temporal.beam_core.pipeline_runner", "PipelineRunner"),
    "CubeSolver": ("core.temporal.beam_core.cube_solver", "CubeSolver"),
    "SolverNotAvailableError": ("core.temporal.beam_core.cube_solver", "SolverNotAvailableError"),
    "bidirectional_expand": ("core.temporal.beam_core.bidirectional_search", "bidirectional_expand"),
}

__all__ = list(_EXPORTS)


def __getattr__(name: str):
    """延迟加载公开符号，避免包导入触发可选运行时依赖。"""
    try:
        module_name, attribute = _EXPORTS[name]
    except KeyError as exc:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}") from exc
    value = getattr(import_module(module_name), attribute)
    globals()[name] = value
    return value
