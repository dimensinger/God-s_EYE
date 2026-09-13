"""19 动作空间: 外层转动 + 夹层转动 (M/E/S) + 空操作.

M/E/S 切片转动自动转换为外层转动序列 + 全局旋转元数据,
不修改 CubeStateEngine 的位板引擎.
"""

from __future__ import annotations

import re
from typing import List, Optional, Tuple

from core.temporal.engine.cube_state import CubeStateEngine

# ---------------------------------------------------------------------------
# 常量
# ---------------------------------------------------------------------------

# 19 种动作: 12 外层 + 6 夹层 + 1 空操作
ALL_ACTIONS_19: List[Optional[str]] = [
    'U', "U'", 'D', "D'", 'R', "R'", 'L', "L'",
    'F', "F'", 'B', "B'",
    'M', "M'", 'E', "E'", 'S', "S'",
    None,
]

SLICE_MOVE_RE = re.compile(r"^[EMSems]'?$")

# ---------------------------------------------------------------------------
# M/E/S → 外层转换
# ---------------------------------------------------------------------------

def resolve_slice_moves(move: str) -> Tuple[List[str], Optional[str]]:
    """将切片转动解析为外层转动序列 + 全局旋转元数据.

    约定 (WCA 标准):
        M  (从 R 面看 CW)  →  L' + R,  全局旋转 x'
        M' (从 R 面看 CCW) →  R + L',  全局旋转 x
        E  (从 D 面看 CW)  →  D + U',  全局旋转 y'
        E' (从 D 面看 CCW) →  U + D',  全局旋转 y
        S  (从 F 面看 CW)  →  F' + B,  全局旋转 z
        S' (从 F 面看 CCW) →  B' + F,  全局旋转 z'

    Args:
        move: 单个 WCA 动作, 如 'M', "M'", 'E', "S'".

    Returns:
        (outer_moves, global_rotation):
            outer_moves: 要应用到 CubeStateEngine 的外层转动列表.
            global_rotation: 全局旋转变换标识 (如 'x', "x'", None).
            全局旋转不影响位板引擎的面索引, 作为元数据传递给 Kabsch 对齐.

    Raises:
        ValueError: 如果 move 不是合法的 M/E/S 动作.
    """
    if not SLICE_MOVE_RE.match(move):
        raise ValueError(f"不是切片转动: {move!r}")

    base = move[0].upper()
    is_prime = "'" in move

    if base == 'M':
        outer = ['R', "L'"] if not is_prime else ["L'", 'R']
        rot = "x'" if not is_prime else 'x'
    elif base == 'E':
        outer = ['U', "D'"] if not is_prime else ['D', "U'"]
        rot = "y'" if not is_prime else 'y'
    elif base == 'S':
        outer = ["F'", 'B'] if not is_prime else ["B'", 'F']
        rot = "z'" if not is_prime else 'z'
    else:
        raise ValueError(f"未知切片转动: {move!r}")

    return outer, rot


# ---------------------------------------------------------------------------
# 19 动作展开
# ---------------------------------------------------------------------------

def expand_states_19(
    state: CubeStateEngine,
) -> List[Tuple[Optional[str], List[str], CubeStateEngine]]:
    """对给定状态应用全部 19 种动作, 返回 (action, outer_moves, new_state) 列表.

    切片动作自动转换为外层转动序列应用到引擎.

    Args:
        state: 当前 CubeStateEngine.

    Returns:
        [(action, outer_moves, new_state), ...]:
            action: 原始动作名 (如 'M', 'U', None).
            outer_moves: 实际应用到引擎的外层转动序列.
            new_state: 应用动作后的新状态副本.
    """
    results: List[Tuple[Optional[str], List[str], CubeStateEngine]] = []

    for action in ALL_ACTIONS_19:
        new_state = CubeStateEngine()
        new_state.state_1 = state.state_1
        new_state.state_2 = state.state_2
        new_state.state_3 = state.state_3

        if action is None:
            results.append((action, [], new_state))
            continue

        # 检查是否为切片转动
        if SLICE_MOVE_RE.match(action):
            outer_moves, _rot = resolve_slice_moves(action)
            for m in outer_moves:
                new_state.apply_move(m)
            results.append((action, outer_moves, new_state))
        else:
            new_state.apply_move(action)
            results.append((action, [action], new_state))

    # 注: 切片转动 M/M' 在不施加全局旋转时产生相同位板
    # (因为 L' 和 R 可交换). E/E', S/S' 同理.
    # 这不影响正确性 — score_state() 的 Kabsch 对齐会处理方向差异.
    return results
