"""束搜索魔方状态追踪包。

包初始化保持轻量；具体实现按属性首次访问时加载。这样导入
``core.beam_core.solver`` 不会隐式加载视频、姿态和可视化依赖。
"""

from __future__ import annotations

from importlib import import_module
from typing import Dict, Tuple


_EXPORTS: Dict[str, Tuple[str, str]] = {
    "BeamNode": ("core.beam_core.beam_node", "BeamNode"),
    "BeamSearchResult": ("core.beam_core.beam_node", "BeamSearchResult"),
    "BeamSearchError": ("core.beam_core.errors", "BeamSearchError"),
    "ExecutionFailedError": ("core.beam_core.errors", "ExecutionFailedError"),
    "TrackingLostError": ("core.beam_core.errors", "TrackingLostError"),
    "SolutionFailedError": ("core.beam_core.errors", "SolutionFailedError"),
    "ALL_ACTIONS_19": ("core.beam_core.action_space", "ALL_ACTIONS_19"),
    "resolve_slice_moves": ("core.beam_core.action_space", "resolve_slice_moves"),
    "expand_states_19": ("core.beam_core.action_space", "expand_states_19"),
    "ALL_ACTIONS": ("core.beam_core.beam_search", "ALL_ACTIONS"),
    "expand_states": ("core.beam_core.beam_search", "expand_states"),
    "score_state": ("core.beam_core.beam_search", "score_state"),
    "normalize_pose": ("core.beam_core.beam_search", "normalize_pose"),
    "compute_visible_facelets": ("core.beam_core.beam_search", "compute_visible_facelets"),
    "compute_score_threshold": ("core.beam_core.beam_search", "compute_score_threshold"),
    "align_observed_to_standard": ("core.beam_core.beam_search", "align_observed_to_standard"),
    "swap_d_rows": ("core.beam_core.beam_search", "swap_d_rows"),
    "is_frame_reliable": ("core.beam_core.beam_search", "is_frame_reliable"),
    "has_observation_contradiction": ("core.beam_core.beam_search", "has_observation_contradiction"),
    "expand_multi_step": ("core.beam_core.beam_search", "expand_multi_step"),
    "build_output_queues": ("core.beam_core.beam_search", "build_output_queues"),
    "handle_fallback": ("core.beam_core.beam_search", "handle_fallback"),
    "run_beam_search": ("core.beam_core.beam_search", "run_beam_search"),
    "run_beam_search_adaptive": ("core.beam_core.beam_search", "run_beam_search_adaptive"),
    "PipelineRunner": ("core.beam_core.pipeline_runner", "PipelineRunner"),
    "CubeSolver": ("core.beam_core.cube_solver", "CubeSolver"),
    "SolverNotAvailableError": ("core.beam_core.cube_solver", "SolverNotAvailableError"),
    "bidirectional_expand": ("core.beam_core.bidirectional_search", "bidirectional_expand"),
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
