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
    action: Optional[str] = None   # 13 种动作之一, None = no-op, root 为 None
    cumulative_score: float = 0.0
    depth: int = 0                 # 帧序号, 0 = 初始帧
    per_frame_scores: List[float] = field(default_factory=list)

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
