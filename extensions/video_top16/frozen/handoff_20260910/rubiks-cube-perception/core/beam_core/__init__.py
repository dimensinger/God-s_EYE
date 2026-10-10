"""beam_core: 束搜索魔方状态追踪引擎."""

from beam_core.beam_node import BeamNode, BeamSearchResult
from beam_core.errors import (
    BeamSearchError,
    ExecutionFailedError,
    TrackingLostError,
    SolutionFailedError,
)
from beam_core.action_space import (
    ALL_ACTIONS_19,
    resolve_slice_moves,
    expand_states_19,
)
from beam_core.beam_search import (
    ALL_ACTIONS,
    expand_states,
    score_state,
    normalize_pose,
    compute_visible_facelets,
    compute_score_threshold,
    align_observed_to_standard,
    normalize_serialized_body_frame,
    swap_d_rows,
    is_frame_reliable,
    has_observation_contradiction,
    expand_multi_step,
    build_output_queues,
    handle_fallback,
    run_beam_search,
    run_beam_search_adaptive,
)
from beam_core.pipeline_runner import PipelineRunner
from beam_core.cube_solver import CubeSolver, SolverNotAvailableError
from beam_core.bidirectional_search import bidirectional_expand

__all__ = [
    # 数据结构
    "BeamNode",
    "BeamSearchResult",
    # 异常
    "BeamSearchError",
    "ExecutionFailedError",
    "TrackingLostError",
    "SolutionFailedError",
    # 动作空间
    "ALL_ACTIONS",
    "ALL_ACTIONS_19",
    "resolve_slice_moves",
    "expand_states",
    "expand_states_19",
    # 评分 & 对齐
    "score_state",
    "normalize_pose",
    "compute_visible_facelets",
    "compute_score_threshold",
    "align_observed_to_standard",
    "normalize_serialized_body_frame",
    "swap_d_rows",
    # 可靠帧
    "is_frame_reliable",
    "has_observation_contradiction",
    # 多步展开
    "expand_multi_step",
    # 回溯 & 兜底
    "build_output_queues",
    "handle_fallback",
    # 主循环
    "run_beam_search",
    "run_beam_search_adaptive",
    # 管线
    "PipelineRunner",
    # 求解器
    "CubeSolver",
    "SolverNotAvailableError",
    # 双向搜索
    "bidirectional_expand",
]
