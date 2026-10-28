"""束搜索数据结构: BeamNode 与 BeamSearchResult."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional


@dataclass
class BeamNode:
    """束搜索树中的一个节点.

    每个节点代表某一帧的一个假设逻辑状态,
    由对 parent 的状态施加 action 得到.
    """

    state: Any  # CubeStateEngine (避免循环导入, 用 Any)
    parent: Optional[BeamNode] = None
    action: Optional[str] = None   # 19 种动作之一, None = no-op, root 为 None
    cumulative_score: float = 0.0
    depth: int = 0                 # 帧序号, 0 = 初始帧
    per_frame_scores: List[float] = field(default_factory=list)

    # ── 自适应 k 步束搜索新增字段 ──
    frame_index: Optional[int] = None       # 原始视频帧索引 (可靠帧才有意义)
    is_reliable: bool = False               # 是否附着在可靠帧
    candidate_id: int = 0                   # beam 内唯一 ID (调试用)
    fallback_info: Optional[Dict[str, Any]] = None  # 兜底产出的元数据
    intermediate_expansion_depth: int = 0   # k 步展开内的子步深度 (0 = 在可靠帧边界)
    per_frame_score: float = 0.0            # 当前帧的单帧评分 (非累计, 用于 beam 选择)
    source_rank: int = 0                    # 母节点在上一个 beam 中的排名 (1-based, 诊断用)

    def get_path(self) -> List[str]:
        """回溯父链, 返回从根到此节点的 action 序列 (不含 None)."""
        actions: List[str] = []
        node: Optional[BeamNode] = self
        while node is not None:
            if node.action is not None:
                actions.append(node.action)
            node = node.parent
        actions.reverse()
        return actions

    def get_path_nodes(self) -> List[BeamNode]:
        """回溯父链, 返回从根到此节点的全部节点列表."""
        nodes: List[BeamNode] = []
        node: Optional[BeamNode] = self
        while node is not None:
            nodes.append(node)
            node = node.parent
        nodes.reverse()
        return nodes


@dataclass
class BeamSearchResult:
    """束搜索完整输出."""

    confirmed_actions: List[str] = field(default_factory=list)
    final_path: List[BeamNode] = field(default_factory=list)
    beam_history: List[List[BeamNode]] = field(default_factory=list)
    per_frame_logs: List[Dict[str, Any]] = field(default_factory=list)
    total_frames: int = 0
    beam_width: int = 1
    greedy_mode: bool = True
    initial_state_colors: List[int] = field(default_factory=list)

    # ── 自适应 k 步束搜索新增字段 ──
    action_queue: List[str] = field(default_factory=list)        # 精确帧间操作序列
    aligned_queue: List[BeamNode] = field(default_factory=list)  # 每可靠帧状态快照
    fallback_triggered: bool = False                             # 是否触发兜底
    fallback_details: Optional[Dict[str, Any]] = None            # 兜底详情
    execution_error: Optional[str] = None                        # 搜索中断原因
    total_expansions: int = 0                                    # 总候选评估数
    peak_branching: int = 0                                      # 峰值分支数
    reliable_frame_count: int = 0                                # 可靠帧数量
    reliable_beam_history: List[Dict[str, Any]] = field(default_factory=list)
    # 每项: {'frame_id': int, 'k': int, 'N': int,
    #         'candidates': [{'source_rank': int, 'per_frame_score': float,
    #                          'action': str, 'state': ..., 'cumulative_score': float}]}
