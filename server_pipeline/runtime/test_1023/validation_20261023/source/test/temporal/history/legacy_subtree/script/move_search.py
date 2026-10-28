"""穷举搜索: 从 f150 初始状态出发, 找匹配 f187 观测的最优动作序列.

不剪枝 (仅跳过直接逆操作), 最大深度 6, 19 动作空间.
Benchmark: 测量总节点数、耗时、吞吐量.
"""

import sys
import time
import pickle
import signal
import tracemalloc
from pathlib import Path
from typing import Optional, List, Tuple, Dict
from collections import Counter
import numpy as np
import cv2

_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_ROOT))
sys.path.insert(0, str(_ROOT / 'Vedio_beam_search'))

from core.utils import camera_matrix, BASE_POSITIONS, FACE_NORMALS
from core.utils.cube_model import FACELET_TO_FACE
from engine.cube_state import CubeStateEngine
from beam_core.action_space import expand_states_19, resolve_slice_moves, SLICE_MOVE_RE
from beam_core.beam_search import (
    _score_state_aligned,
    align_observed_to_standard,
    compute_visible_facelets,
    UNKNOWN,
)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

INVERSE_MAP: Dict[Optional[str], Optional[str]] = {
    'U': "U'", "U'": 'U', 'D': "D'", "D'": 'D',
    'R': "R'", "R'": 'R', 'L': "L'", "L'": 'L',
    'F': "F'", "F'": 'F', 'B': "B'", "B'": 'B',
    'M': "M'", "M'": 'M', 'E': "E'", "E'": 'E',
    'S': "S'", "S'": 'S', None: None,
}

ALL_ACTIONS: List[Optional[str]] = [
    'U', "U'", 'D', "D'", 'R', "R'", 'L', "L'",
    'F', "F'", 'B', "B'",
    'M', "M'", 'E', "E'", 'S', "S'",
    None,
]


def _copy_state(eng: CubeStateEngine) -> CubeStateEngine:
    new_eng = CubeStateEngine()
    new_eng.state_1 = eng.state_1
    new_eng.state_2 = eng.state_2
    new_eng.state_3 = eng.state_3
    new_eng.thetas = list(eng.thetas)
    return new_eng


def _apply_single_action(eng: CubeStateEngine, act: str) -> None:
    if SLICE_MOVE_RE.match(act):
        outer_moves, _ = resolve_slice_moves(act)
        for m in outer_moves:
            eng.apply_move(m)
    else:
        eng.apply_move(act)


# ---------------------------------------------------------------------------
# DFS 穷举搜索
# ---------------------------------------------------------------------------

# 全局句柄, 供 signal handler 在中断时打印部分结果
_search_best_score = -1.0
_search_best_path: Optional[List[str]] = None
_search_total_nodes = 0
_search_t_start = 0.0
_search_depth_counts: Counter = Counter()


def _sigint_handler(signum, frame):
    """Ctrl+C 时打印当前最优结果再退出."""
    elapsed = time.perf_counter() - _search_t_start
    print(f"\n\n{'='*60}")
    print(f"[中断] 用户取消搜索")
    print(f"已访问节点: {_search_total_nodes:,}")
    print(f"当前最优分: {_search_best_score:.1f}")
    print(f"当前最优路径: {' '.join(_search_best_path) if _search_best_path else '(root)'}")
    print(f"各深度节点分布: {dict(sorted(_search_depth_counts.items()))}")
    print(f"已耗时: {elapsed:.1f}s ({elapsed/60:.1f}min)")
    print(f"{'='*60}")
    sys.exit(1)


signal.signal(signal.SIGINT, _sigint_handler)


def _estimate_total_nodes(max_depth: int) -> int:
    """估算总节点数 (仅跳过逆操作)."""
    total = 1  # root
    # 每层: 第1层最多19个子节点, 后续每层最多18个 (跳过逆操作)
    # 实际上: depth=0有19个分支, depth=1有18个, ...
    leaves_at_depth = 1
    for d in range(max_depth):
        if d == 0:
            leaves_at_depth *= 19
        else:
            leaves_at_depth *= 18
        total += leaves_at_depth
    return total


def exhaustive_search(
    initial_state: CubeStateEngine,
    aligned_target: List[int],
    visible_target: List[int],
    max_depth: int = 6,
    progress_interval: int = 500_000,
) -> Tuple[Optional[List[str]], float, int, float]:
    """DFS 穷举搜索最优动作序列.

    Args:
        initial_state: f150 的 CubeStateEngine (已应用打乱).
        aligned_target: f187 经 Kabsch 对齐后的 54 颜色 (Engine 排序).
        visible_target: f187 的可见面元索引列表.
        max_depth: 最大搜索深度.
        progress_interval: 每 N 个节点报告一次进度.

    Returns:
        (best_path, best_score, total_nodes, elapsed_seconds)
    """
    global _search_best_score, _search_best_path, _search_total_nodes
    global _search_t_start, _search_depth_counts

    _search_best_score = -1.0
    _search_best_path = None
    _search_total_nodes = 0
    _search_depth_counts = Counter()

    best_score: float = -1.0
    best_path: Optional[List[str]] = None
    total_nodes: int = 0
    depth_counts: Counter = Counter()
    t_start = time.perf_counter()
    _search_t_start = t_start
    next_report = progress_interval

    def dfs(state: CubeStateEngine, depth: int, path: List[str],
            last_action: Optional[str]):
        nonlocal best_score, best_path, total_nodes, next_report
        global _search_best_score, _search_best_path, _search_total_nodes
        global _search_depth_counts

        depth_counts[depth] += 1
        _search_depth_counts = depth_counts

        # 每层评分
        score = _score_state_aligned(state, aligned_target, visible_target)
        if score > best_score:
            best_score = score
            best_path = list(path)
            _search_best_score = score
            _search_best_path = best_path
            elapsed = time.perf_counter() - t_start
            print(f"  [新最优] depth={depth} score={score:.1f} "
                  f"path={' '.join(path) if path else '(root)'}"
                  f" | nodes={total_nodes:,} elapsed={elapsed:.1f}s")

        if depth >= max_depth:
            return

        for action in ALL_ACTIONS:
            # 跳过直接逆操作
            if action is not None and INVERSE_MAP.get(action) == last_action:
                continue
            # 跳过连续 None
            if action is None and last_action is None:
                continue

            total_nodes += 1
            _search_total_nodes = total_nodes
            if total_nodes >= next_report:
                elapsed = time.perf_counter() - t_start
                rate = total_nodes / elapsed if elapsed > 0 else 0
                # ETA 基于当前速率和估算剩余节点
                estimated_total = _estimate_total_nodes(max_depth)
                remaining = estimated_total - total_nodes
                eta = remaining / rate if rate > 0 else 0
                print(f"  [进度] nodes={total_nodes:,}/{estimated_total:,} "
                      f"({100*total_nodes/estimated_total:.1f}%) "
                      f"depth={depth} best={best_score:.1f} "
                      f"elapsed={elapsed:.1f}s rate={rate:,.0f} n/s "
                      f"ETA≈{eta:.0f}s")
                next_report = total_nodes + progress_interval

            new_state = _copy_state(state)
            if action is not None:
                _apply_single_action(new_state, action)

            path.append(action if action is not None else "None")
            dfs(new_state, depth + 1, path, action)
            path.pop()

    # 从 root 开始
    estimated = _estimate_total_nodes(max_depth)
    print(f"{'='*60}")
    print(f"穷举搜索配置")
    print(f"{'='*60}")
    print(f"  最大深度:    {max_depth}")
    print(f"  动作空间:    19 (12 face + 6 slice + None)")
    print(f"  剪枝策略:    仅跳过直接逆操作")
    print(f"  估算节点数:  {estimated:,}")
    print(f"  评分函数:    _score_state_aligned (仅迭代可见面元)")
    print(f"  初始 bitboard: {initial_state.state_1:016x} {initial_state.state_2:016x} {initial_state.state_3:016x}")
    print(f"  目标可见面元: {len(visible_target)}")
    print(f"  进度间隔:    {progress_interval:,} 节点")
    print()

    # Root node scoring
    score_root = _score_state_aligned(initial_state, aligned_target, visible_target)
    print(f"  Root 评分: {score_root:.1f}")
    if score_root > best_score:
        best_score = score_root
        best_path = []
        _search_best_score = score_root
        _search_best_path = []
    total_nodes = 1
    _search_total_nodes = 1

    # DFS from root
    print(f"  开始 DFS ...\n")
    dfs(initial_state, 0, [], None)

    elapsed = time.perf_counter() - t_start

    # 各深度统计
    print(f"\n  各深度节点分布:")
    for d in sorted(depth_counts.keys()):
        bar = '█' * min(50, depth_counts[d] // max(1, sum(depth_counts.values()) // 50))
        print(f"    depth={d}: {depth_counts[d]:,}  {bar}")

    return best_path, best_score, total_nodes, elapsed


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    data_dir = Path(_ROOT) / 'Vedio_beam_search' / 'output' / 'test2'

    # ── 加载数据 ──
    f150_path = data_dir / 'f150_data.pkl'
    f187_path = data_dir / 'f187_data.pkl'

    if not f150_path.exists():
        print(f"ERROR: {f150_path} 不存在, 请先运行 demo_adaptive_beam.py")
        sys.exit(1)
    if not f187_path.exists():
        print(f"ERROR: {f187_path} 不存在, 请先运行 demo_adaptive_beam.py")
        sys.exit(1)

    with open(f150_path, 'rb') as f:
        f150 = pickle.load(f)
    with open(f187_path, 'rb') as f:
        f187 = pickle.load(f)

    # ── 构建初始状态 ──
    state = CubeStateEngine()
    state.state_1 = f150['state_1']
    state.state_2 = f150['state_2']
    state.state_3 = f150['state_3']
    state.thetas = list(f150.get('thetas', [0.0]*6))

    print(f"初始面元: {state.get_all_facelets()}")
    print(f"f150 colors_array (前9): {f150['colors_array'][:9]}")
    print(f"f187 colors_array (前9):  {f187['colors_array'][:9]}")
    print()

    # ── 对齐 f187 观测 ──
    f187_colors = f187['colors_array']
    aligned_f187 = list(align_observed_to_standard(f187_colors))
    aligned_f187[27:30], aligned_f187[33:36] = aligned_f187[33:36], aligned_f187[27:30]

    # ── 计算 f187 可见面元 ──
    f187_rvec = f187['rvec']
    K = camera_matrix(3840, 2160, focal_mm=13.0, sensor_h_mm=24.0)
    if f187_rvec is not None:
        rvec = f187_rvec.reshape(3, 1).astype(np.float64)
        visible_f187 = compute_visible_facelets(rvec)
    else:
        # Fallback: 所有颜色已知的面元
        visible_f187 = [i for i, c in enumerate(f187_colors) if c != UNKNOWN]
    print(f"f187 可见面元: {visible_f187}")
    print(f"f187 aligned colors: {[aligned_f187[i] for i in visible_f187]}")
    print()

    # ── Benchmark 内存 ──
    tracemalloc.start()

    # ── 穷举搜索 ──
    best_path, best_score, total_nodes, elapsed = exhaustive_search(
        state, aligned_f187, visible_f187, max_depth=6,
    )

    # ── 内存 ──
    current, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    # ── 结果 ──
    print(f"\n{'='*60}")
    print(f"Benchmark 结果")
    print(f"{'='*60}")
    print(f"最优路径: {' '.join(best_path) if best_path else '(root / 无动作)'}")
    print(f"路径长度: {len(best_path) if best_path else 0}")
    print(f"最优得分: {best_score:.1f}")
    print(f"总节点数: {total_nodes:,}")
    print(f"总耗时:   {elapsed:.1f}s ({elapsed/60:.1f}min)")
    print(f"吞吐量:   {total_nodes/elapsed:,.0f} nodes/s")
    print(f"峰值内存: {peak/1024/1024:.1f} MB")
    print(f"当前内存: {current/1024/1024:.1f} MB")

    # ── 验证 ──
    print(f"\n验证: 应用最优路径到初始状态...")
    verify = _copy_state(state)
    for act in best_path:
        if act != "None":
            _apply_single_action(verify, act)
    print(f"结果面元: {verify.get_all_facelets()}")
    print(f"目标面元 (aligned): {aligned_f187}")
    final_score = _score_state_aligned(verify, aligned_f187, visible_f187)
    print(f"验证得分: {final_score:.1f} (应与最优得分一致: {best_score:.1f})")


if __name__ == "__main__":
    main()
