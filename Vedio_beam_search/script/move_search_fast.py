"""多进程加速穷举搜索: 面元列表 + 置换表 + ProcessPoolExecutor.

不剪枝 (仅跳过直接逆操作), 最大深度 6, 19 动作空间.
M2 芯片优化: 多进程 + 面元列表替代位板操作.
"""

import sys
import time
import pickle
import signal
import tracemalloc
from pathlib import Path
from typing import Optional, List, Tuple, Dict
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import cv2

_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_ROOT))
sys.path.insert(0, str(_ROOT / 'Vedio_beam_search'))

from core.utils import camera_matrix
from engine.cube_state import CubeStateEngine
from engine.move_tables import MOVES
from beam_core.action_space import ALL_ACTIONS_19, resolve_slice_moves, SLICE_MOVE_RE
from beam_core.beam_search import (
    align_observed_to_standard,
    compute_visible_facelets,
    UNKNOWN,
)
from beam_core.beam_search import FACE_NAMES, FACE_RANGES

# ---------------------------------------------------------------------------
# 动作编码 & 置换表
# ---------------------------------------------------------------------------

# 0-11: 12 face moves, 12-17: 6 slice moves, 18: None
ALL_ACTIONS = ALL_ACTIONS_19  # from action_space
ACTION_NAMES = [str(a) if a is not None else "None" for a in ALL_ACTIONS]

# 逆操作映射 (整数编码)
# 0=U,1=U', 2=D,3=D', 4=R,5=R', 6=L,7=L', 8=F,9=F', 10=B,11=B',
# 12=M,13=M', 14=E,15=E', 16=S,17=S', 18=None
INVERSE_CODE: Dict[int, Optional[int]] = {}
for i in range(0, 12, 2):
    INVERSE_CODE[i] = i + 1
    INVERSE_CODE[i + 1] = i
for i in range(12, 18, 2):
    INVERSE_CODE[i] = i + 1
    INVERSE_CODE[i + 1] = i
INVERSE_CODE[18] = None  # None has no inverse


def _build_single_perm(move_name: str) -> List[int]:
    """为单个外层转动构建 54 元素置换表."""
    perm = list(range(54))
    cycles, is_180 = MOVES[move_name]
    if is_180:
        for a, b in cycles:
            perm[a], perm[b] = perm[b], perm[a]
    else:
        for a, b, c, d in cycles:
            old_a, old_b, old_c, old_d = perm[a], perm[b], perm[c], perm[d]
            perm[b] = old_a
            perm[c] = old_b
            perm[d] = old_c
            perm[a] = old_d
    return perm


def build_action_perms() -> List[Tuple[int, ...]]:
    """为全部 19 个动作预计算面元置换表.

    Returns:
        perms[19]: 每个是一个 tuple of 54 ints.
        new_facelets[i] = old_facelets[perms[action][i]]
    """
    perms: List[Tuple[int, ...]] = []

    for action in ALL_ACTIONS:
        if action is None:
            perms.append(tuple(range(54)))
            continue

        # 获取外层转动列表
        if SLICE_MOVE_RE.match(action):
            outer_moves, _ = resolve_slice_moves(action)
        else:
            outer_moves = [action]

        # 顺序组合置换: composed[i] = first[second[i]]
        composed = list(range(54))
        for move in outer_moves:
            move_perm = _build_single_perm(move)
            composed = [composed[move_perm[i]] for i in range(54)]

        perms.append(tuple(composed))

    return perms


# ---------------------------------------------------------------------------
# Worker
# ---------------------------------------------------------------------------

def _worker_dfs(
    worker_id: int,
    root_action_idx: int,
    initial_facelets: Tuple[int, ...],
    perms: List[Tuple[int, ...]],
    inv_map: Dict[int, Optional[int]],
    aligned_target: Tuple[int, ...],
    visible_target: List[int],
    max_depth: int,
    progress_interval: int,
) -> dict:
    """单个 worker 的 DFS 搜索, 从 root_action_idx 分支开始.

    Args:
        worker_id: 标识 (用于日志).
        root_action_idx: 0-18, 本 worker 负责的根动作索引.
        initial_facelets: f150 的 54 面元 (根状态).
        perms: 19 个面元置换表.
        inv_map: 逆操作映射.
        aligned_target: f187 对齐后的 54 颜色.
        visible_target: f187 可见面元索引.
        max_depth: 最大搜索深度.
        progress_interval: 进度报告间隔.

    Returns:
        dict with best_score, best_path, total_nodes, elapsed, depth_counts.
    """
    # ── 应用根动作 ──
    if root_action_idx == 18:  # None
        facelets = list(initial_facelets)
        path_start = ["None"]
        last_act = 18
    else:
        p = perms[root_action_idx]
        facelets = [initial_facelets[p[i]] for i in range(54)]
        path_start = [ACTION_NAMES[root_action_idx]]
        last_act = root_action_idx

    best_score: float = -1.0
    best_paths: List[List[str]] = []  # 收集所有最优解
    total_nodes: int = 0
    depth_counts: Counter = Counter()
    t_start = time.perf_counter()
    next_report = progress_interval

    # ── DFS ──
    def dfs(cur_facelets: List[int], depth: int, path: List[str], last_action: int):
        nonlocal best_score, best_paths, total_nodes, next_report

        depth_counts[depth] += 1

        # 评分 (inline 热路径)
        matches = 0.0
        for idx in visible_target:
            if aligned_target[idx] != 7 and cur_facelets[idx] == aligned_target[idx]:
                matches += 1.0
        score = matches

        if score > best_score:
            best_score = score
            best_paths = [list(path)]
            elapsed = time.perf_counter() - t_start
            print(f"  [W{worker_id}] ★ depth={depth} score={score:.1f} "
                  f"path={' '.join(path)} | nodes={total_nodes:,} elapsed={elapsed:.1f}s",
                  flush=True)
        elif score == best_score and best_score > -1:
            best_paths.append(list(path))
            elapsed = time.perf_counter() - t_start
            print(f"  [W{worker_id}] ＝ depth={depth} score={score:.1f} "
                  f"path={' '.join(path)} | nodes={total_nodes:,} elapsed={elapsed:.1f}s",
                  flush=True)

        if depth >= max_depth:
            return

        for act_code in range(19):
            # 跳过直接逆操作
            prev = inv_map.get(act_code)
            if prev is not None and prev == last_action:
                continue
            # 跳过连续 None
            if act_code == 18 and last_action == 18:
                continue

            total_nodes += 1
            if total_nodes >= next_report:
                elapsed = time.perf_counter() - t_start
                rate = total_nodes / elapsed if elapsed > 0 else 0
                print(f"  [W{worker_id}] nodes={total_nodes:,} depth={depth} "
                      f"best={best_score:.1f} elapsed={elapsed:.1f}s "
                      f"rate={rate:,.0f} n/s", flush=True)
                next_report = total_nodes + progress_interval

            # 应用置换: new[i] = old[perm[i]]
            p = perms[act_code]
            new_facelets = [cur_facelets[p[i]] for i in range(54)]

            path.append(ACTION_NAMES[act_code])
            dfs(new_facelets, depth + 1, path, act_code)
            path.pop()

    dfs(facelets, 1, path_start, last_act)

    elapsed = time.perf_counter() - t_start
    return {
        'worker_id': worker_id,
        'best_score': best_score,
        'best_paths': best_paths,
        'total_nodes': total_nodes,
        'elapsed': elapsed,
        'depth_counts': dict(depth_counts),
    }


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
    state.thetas = list(f150.get('thetas', [0.0] * 6))

    # 提取初始面元列表 (只做一次)
    initial_facelets = tuple(state.get_all_facelets())
    print(f"初始面元 (前18): {list(initial_facelets[:18])}")
    print(f"f150 bitboard: {state.state_1:016x} {state.state_2:016x} {state.state_3:016x}")

    # ── 对齐 f187 观测 ──
    f187_colors = f187['colors_array']
    aligned_f187 = list(align_observed_to_standard(f187_colors))
    aligned_f187[27:30], aligned_f187[33:36] = aligned_f187[33:36], aligned_f187[27:30]
    aligned_target = tuple(aligned_f187)
    print(f"f187 aligned (前18): {list(aligned_target[:18])}")

    # ── 计算 f187 可见面元 ──
    f187_rvec = f187['rvec']
    K = camera_matrix(3840, 2160, focal_mm=13.0, sensor_h_mm=24.0)
    if f187_rvec is not None:
        rvec = f187_rvec.reshape(3, 1).astype(np.float64)
        visible_f187 = compute_visible_facelets(rvec)
    else:
        visible_f187 = [i for i, c in enumerate(f187_colors) if c != UNKNOWN]
    print(f"f187 可见面元数: {len(visible_f187)}")

    # ── 预计算置换表 ──
    print("构建 19 动作面元置换表...")
    t0 = time.perf_counter()
    perms = build_action_perms()
    print(f"  完成 ({time.perf_counter() - t0:.2f}s)")

    max_depth = 6
    num_workers = 8

    # 估算总节点数
    estimated = 1
    leaves = 1
    for d in range(max_depth):
        leaves *= (19 if d == 0 else 18)
        estimated += leaves
    print(f"\n{'='*60}")
    print(f"多进程穷举搜索 (M2 加速版)")
    print(f"{'='*60}")
    print(f"  Worker 数:    {num_workers}")
    print(f"  最大深度:     {max_depth}")
    print(f"  动作空间:     19")
    print(f"  估算总节点:   {estimated:,}")
    print(f"  初始面元数:   {len(initial_facelets)}")
    print(f"  可见面元数:   {len(visible_f187)}")
    print()

    # ── Root 评分 ──
    matches = 0.0
    for idx in visible_f187:
        if aligned_target[idx] != 7 and initial_facelets[idx] == aligned_target[idx]:
            matches += 1.0
    print(f"  Root 评分: {matches:.1f}\n")

    # ── Benchmark ──
    tracemalloc.start()
    t_start = time.perf_counter()

    # 使用 ProcessPoolExecutor 分发 19 个根分支
    worker_args = []
    for i in range(19):
        worker_args.append((
            i, i, initial_facelets, perms, INVERSE_CODE,
            aligned_target, visible_f187, max_depth, 500_000,
        ))

    all_best_score = matches
    all_best_paths: List[List[str]] = [[]]  # root path
    total_nodes = 1  # root

    print(f"启动 {num_workers} 个 worker 探索 19 个根分支...\n")

    with ProcessPoolExecutor(max_workers=num_workers) as executor:
        futures = []
        for w_id, root_act, *args in worker_args:
            f = executor.submit(_worker_dfs, w_id, root_act, *args)
            futures.append(f)

        for future in futures:
            try:
                result = future.result()
            except Exception as e:
                print(f"  Worker 异常: {e}", flush=True)
                continue

            print(f"  [W{result['worker_id']}] 完成: "
                  f"nodes={result['total_nodes']:,} "
                  f"best={result['best_score']:.1f} "
                  f"(找到 {len(result['best_paths'])} 个最优解) "
                  f"elapsed={result['elapsed']:.1f}s",
                  flush=True)

            total_nodes += result['total_nodes']
            if result['best_score'] is not None:
                if result['best_score'] > all_best_score:
                    all_best_score = result['best_score']
                    all_best_paths = result['best_paths']
                elif result['best_score'] == all_best_score:
                    all_best_paths.extend(result['best_paths'])

    elapsed = time.perf_counter() - t_start

    # ── 内存 ──
    current, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    # ── 结果 ──
    print(f"\n{'='*60}")
    print(f"Benchmark 结果 (多进程加速版)")
    print(f"{'='*60}")
    print(f"最优得分: {all_best_score:.1f} / {len(visible_f187)} 可见面元")
    print(f"最优解数: {len(all_best_paths)}")
    print(f"总节点数: {total_nodes:,}")
    print(f"总耗时:   {elapsed:.1f}s ({elapsed/60:.1f}min)")
    print(f"吞吐量:   {total_nodes/elapsed:,.0f} nodes/s")
    print(f"峰值内存: {peak/1024/1024:.1f} MB")

    # ── 生成最优解详情 (按面元分面) ──
    COLOR_NAMES = {0: 'W', 1: 'Y', 2: 'G', 3: 'B', 4: 'R', 5: 'O', 7: '?'}
    lines: List[str] = []

    lines.append("# 穷举搜索最优解报告\n")
    lines.append(f"**搜索空间**: 19 动作 × 深度 6, 仅跳过直接逆操作\n")
    lines.append(f"**总节点数**: {total_nodes:,}\n")
    lines.append(f"**总耗时**: {elapsed:.1f}s\n")
    lines.append(f"**最优得分**: {all_best_score:.0f} / {len(visible_f187)} 可见面元\n")
    lines.append(f"**最优解数量**: {len(all_best_paths)}\n")

    # 面元颜色对照表
    color_to_name = {0: 'White', 1: 'Yellow', 2: 'Green', 3: 'Blue', 4: 'Red', 5: 'Orange', 7: '?'}

    # f150 初始状态面元
    f150_facelets = list(initial_facelets)
    lines.append("\n## 初始状态 (f150)\n")
    lines.append("| 面 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 |\n")
    lines.append("|------|---|---|---|---|---|---|---|---|---|\n")
    for fname, frange in zip(FACE_NAMES, FACE_RANGES):
        cells = [color_to_name.get(f150_facelets[i], '?') for i in frange]
        lines.append(f"| {fname} | " + " | ".join(cells) + " |\n")

    # 目标 f187 可见面元
    lines.append("\n## 目标观测 (f187, aligned)\n")
    lines.append(f"可见面元索引: {visible_f187}\n\n")
    lines.append("| 面 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 |\n")
    lines.append("|------|---|---|---|---|---|---|---|---|---|\n")
    for fname, frange in zip(FACE_NAMES, FACE_RANGES):
        cells = []
        for i in frange:
            c = aligned_target[i]
            name = color_to_name.get(c, '?')
            if c == 7:
                name = '_' + name + '_'
            cells.append(name)
        lines.append(f"| {fname} | " + " | ".join(cells) + " |\n")

    # 每个最优解详情
    lines.append(f"\n## 全部最优解 ({len(all_best_paths)} 个)\n")
    for sol_idx, path in enumerate(all_best_paths):
        # 应用路径
        cur = list(initial_facelets)
        for act_name in path:
            if act_name != "None":
                act_idx = ACTION_NAMES.index(act_name)
                p = perms[act_idx]
                cur = [cur[p[i]] for i in range(54)]

        # 每面得分
        face_scores = {}
        for fname, frange in zip(FACE_NAMES, FACE_RANGES):
            fm = 0
            for i in frange:
                if i in visible_f187 and aligned_target[i] != 7 and cur[i] == aligned_target[i]:
                    fm += 1
            face_scores[fname] = fm

        path_str = ' '.join(path) if path else '(root)'
        lines.append(f"### 解 {sol_idx + 1}: `{path_str}` (长度 {len(path)})\n")
        lines.append(f"| 面 | 得分 | 结果面元 | 目标面元 |\n")
        lines.append(f"|------|------|----------|----------|\n")
        for fname, frange in zip(FACE_NAMES, FACE_RANGES):
            result_cells = ''.join(COLOR_NAMES.get(cur[i], '?') for i in frange)
            target_cells = ''.join(COLOR_NAMES.get(aligned_target[i], '?') for i in frange)
            lines.append(f"| {fname} | {face_scores[fname]}/9 | {result_cells} | {target_cells} |\n")
        lines.append("")

    # 写文件
    out_path = data_dir / 'best_solution.md'
    with open(out_path, 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines))
    print(f"\n最优解报告已写入: {out_path}")
    print(f"共 {len(all_best_paths)} 个最优解 (得分 {all_best_score:.0f}/{len(visible_f187)})")


if __name__ == "__main__":
    main()
