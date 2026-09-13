"""外部魔方求解器封装 (Kociemba / twophase).

用于束搜索失败时的兜底解算:
从最近的已知可靠状态出发, 调用外部求解器找到到达复原态的公式.
"""

from __future__ import annotations

import logging
from importlib import import_module
from typing import Any, Dict, List, Optional

logger = logging.getLogger("cube_solver")

# 颜色 ID → Kociemba 面字符
_COLOR_TO_FACE_CHAR = {
    0: 'U',   # White  → U
    4: 'R',   # Red    → R
    2: 'F',   # Green  → F
    1: 'D',   # Yellow → D
    5: 'L',   # Orange → L
    3: 'B',   # Blue   → B
}


class SolverNotAvailableError(RuntimeError):
    """求解器库不可用."""


class CubeSolver:
    """封装 Kociemba 两阶段求解器, 作为束搜索的回退机制.

    用法:
        solver = CubeSolver()
        if solver.available:
            solution = solver.solve(state)  # -> ['R', 'U', "R'", ...]
    """

    SOLVER_LIBS = ['twophase', 'kociemba']

    def __init__(self, max_length: int = 22) -> None:
        self.max_length = max_length
        self._solver_module: Any = None
        self._solver_name: Optional[str] = None
        self._init_solver()

    def _init_solver(self) -> None:
        """尝试按优先级导入可用的求解器库."""
        for lib_name in self.SOLVER_LIBS:
            try:
                self._solver_module = import_module(lib_name)
                self._solver_name = lib_name
                logger.info("CubeSolver: 使用 %s", lib_name)
                return
            except ImportError:
                continue
        logger.warning("CubeSolver: 无可用求解器 (尝试过 %s)", self.SOLVER_LIBS)

    @property
    def available(self) -> bool:
        """求解器是否可用."""
        return self._solver_module is not None

    @staticmethod
    def state_to_facelet_string(state: Any) -> str:
        """将 CubeStateEngine 转换为 Kociemba 兼容的 54 字符面片字符串.

        Kociemba 格式: UUUUUUUUURRRRRRRRRFFFFFFFFFDDDDDDDDDLLLLLLLLLBBBBBBBBB
        顺序: U(9), R(9), F(9), D(9), L(9), B(9).

        Args:
            state: CubeStateEngine (有 get_all_facelets 方法).

        Returns:
            长度 54 的字符串, 每字符代表一个面片的 Kociemba 颜色.
        """
        facelets = state.get_all_facelets()
        if len(facelets) != 54:
            raise ValueError(f"状态面元数异常: {len(facelets)} (预期 54)")

        return ''.join(
            _COLOR_TO_FACE_CHAR.get(c, '?') for c in facelets
        )

    def solve(self, state: Any) -> Optional[List[str]]:
        """调用外部求解器, 返回 state → solved 公式.

        Args:
            state: CubeStateEngine.

        Returns:
            动作序列 或 None (求解失败/不可用).
        """
        if not self.available:
            return None

        facelet_str = self.state_to_facelet_string(state)
        return self._invoke_solver(facelet_str)

    def solve_between(self, state_a: Any, state_b: Any) -> Optional[List[str]]:
        """求 state_a → state_b 的合法操作序列 (经过复原态).

        实现: solve(A→solved) + inverse(solve(B→solved)).
        注意: 此路径经过复原态, 不一定是最短路径, 但保证合法.
        """
        if not self.available:
            return None

        sol_a = self.solve(state_a)
        sol_b = self.solve(state_b)
        if sol_a is None or sol_b is None:
            return None

        # inverse of B→solved: reverse order + invert each move
        inv_sol_b = [self._invert_move(m) for m in reversed(sol_b)]
        return sol_a + inv_sol_b

    @staticmethod
    def _invert_move(move: str) -> str:
        """逆操作: R→R', R'→R, R2→R2."""
        if move.endswith("'"):
            return move[:-1]
        if move.endswith('2'):
            return move
        return move + "'"

    def _invoke_solver(self, facelet_str: str) -> Optional[List[str]]:
        """底层: 调用求解器库, 解析结果."""
        try:
            if self._solver_name == 'twophase':
                result = self._solver_module.solve(
                    facelet_str, self.max_length, timeout=3000)
            elif self._solver_name == 'kociemba':
                result = self._solver_module.solve(facelet_str)
            else:
                return None

            if result is None:
                return None

            if isinstance(result, str):
                return result.strip().split()
            if isinstance(result, list):
                return [str(m) for m in result]
            return None

        except Exception:
            logger.exception("CubeSolver._invoke_solver 异常")
            return None
