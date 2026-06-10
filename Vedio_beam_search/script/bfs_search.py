"""BFS 去重搜索: 从 f150 初始状态出发, 构建 6 步距离表.

BFS 保证每个唯一状态只访问一次, 首次遇到即最短路径.
同时评分所有状态 (vs f187), 收集所有最优候选.

保存:
  - bfs_table_depth6.pkl: 全量距离表 {state_hash → (depth, parent_hash, action)}
    用于路径重建和后续查询
  - bfs_best_f187.pkl: f187 的 152 个最优候选 {state_hash → (score, depth, path)}
"""

import sys
import time
import pickle
from pathlib import Path
from typing import Dict, Tuple, List, Optional
import numpy as np

_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_ROOT))
sys.path.insert(0, str(_ROOT / 'Vedio_beam_search'))

from engine.cube_state import CubeStateEngine
from engine.move_tables import MOVES
from beam_core.beam_search import (
    align_observed_to_standard,
    compute_visible_facelets,
    UNKNOWN,
)

# ---------------------------------------------------------------------------
# 动作 & 置换表 (从 move_search_fast.py 复用)
# ---------------------------------------------------------------------------
import re as _re
SLICE_MOVE_RE = _re.compile(r"^[EMSems]'?$")

ALL_ACTIONS = ['U', "U'", 'D', "D'", 'R', "R'", 'L', "L'",
               'F', "F'", 'B', "B'", 'M', "M'", 'E', "E'", 'S', "S'", None]

INVERSE_CODE: Dict[int, Optional[int]] = {}
for i in range(0, 12, 2):
    INVERSE_CODE[i] = i + 1
    INVERSE_CODE[i + 1] = i
for i in range(12, 18, 2):
    INVERSE_CODE[i] = i + 1
    INVERSE_CODE[i + 1] = i
INVERSE_CODE[18] = None


def _resolve_slice(move: str):
    base = move[0].upper()
    is_prime = "'" in move
    if base == 'M':
        return (['R', "L'"], None) if not is_prime else (["L'", 'R'], None)
    elif base == 'E':
        return (['U', "D'"], None) if not is_prime else (['D', "U'"], None)
    elif base == 'S':
        return (["F'", 'B'], None) if not is_prime else (["B'", 'F'], None)
    raise ValueError(move)


def _build_single_perm(move_name: str) -> List[int]:
    perm = list(range(54))
    cycles, is_180 = MOVES[move_name]
    if is_180:
        for a, b in cycles:
            perm[a], perm[b] = perm[b], perm[a]
    else:
        for a, b, c, d in cycles:
            oa, ob, oc, od = perm[a], perm[b], perm[c], perm[d]
            perm[b] = oa
            perm[c] = ob
            perm[d] = oc
            perm[a] = od
    return perm


def build_action_perms() -> List[Tuple[int, ...]]:
    perms = []
    for action in ALL_ACTIONS:
        if action is None:
            perms.append(tuple(range(54)))
            continue
        if SLICE_MOVE_RE.match(action):
            outer_moves, _ = _resolve_slice(action)
        else:
            outer_moves = [action]
        composed = list(range(54))
        for move in outer_moves:
            mp = _build_single_perm(move)
            composed = [composed[mp[i]] for i in range(54)]
        perms.append(tuple(composed))
    return perms


def apply_perm(facelets: bytes, act_idx: int, perms: List[Tuple[int, ...]]) -> bytes:
    """应用置换到 bytes 状态, 返回新 bytes."""
    p = perms[act_idx]
    return bytes(facelets[p[i]] for i in range(54))


def reconstruct_path(state: bytes, parents: Dict[bytes, Tuple[bytes, int]],
                     root: bytes) -> List[str]:
    """从 parent 指针重建动作路径."""
    path = []
    cur = state
    while cur != root:
        parent, act_idx = parents[cur]
        path.append(ALL_ACTIONS[act_idx])
        cur = parent
    path.reverse()
    return [str(a) if a is not None else "None" for a in path]


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    data_dir = Path(_ROOT) / 'Vedio_beam_search' / 'output' / 'test2'

    # ── 加载数据 ──
    with open(data_dir / 'f150_data.pkl', 'rb') as f:
        f150 = pickle.load(f)
    with open(data_dir / 'f187_data.pkl', 'rb') as f:
        f187 = pickle.load(f)

    # 构建初始状态
    st = CubeStateEngine()
    st.state_1 = f150['state_1']
    st.state_2 = f150['state_2']
    st.state_3 = f150['state_3']
    S0_colors = bytes(st.get_all_facelets())        # 保留颜色, 用于评分转换
    initial_facelets = bytes(range(54))              # identity 置换
    print(f"S0 颜色 (前18): {list(S0_colors)[:18]}...")
    print(f"S0 置换 (前18): {list(initial_facelets)[:18]}...")

    # 对齐 f187
    f187_colors = f187['colors_array']
    aligned_f187 = list(align_observed_to_standard(f187_colors))
    aligned_f187[27:30], aligned_f187[33:36] = aligned_f187[33:36], aligned_f187[27:30]
    aligned_target = tuple(aligned_f187)

    # f187 可见面元
    if f187['rvec'] is not None:
        rvec = f187['rvec'].reshape(3, 1).astype(np.float64)
        visible_f187 = compute_visible_facelets(rvec)
    else:
        visible_f187 = [i for i, c in enumerate(f187_colors) if c != UNKNOWN]
    print(f"f187 可见面元: {visible_f187}")

    # 置换表
    perms = build_action_perms()

    # ══════════════════════════════════════════════════════════════════════
    # BFS
    # ══════════════════════════════════════════════════════════════════════
    print(f"\n{'='*60}")
    print(f"BFS 去重搜索 (max_depth=6)")
    print(f"{'='*60}")

    # seen: state → (depth, parent_state, action_from_parent)
    # 用 bytes 作为 key (比 tuple 省内存 ~5x)
    seen: Dict[bytes, Tuple[int, Optional[bytes], int]] = {
        initial_facelets: (0, None, -1)
    }
    # parents: child → (parent, action)  用于路径重建 (所有状态)
    parents: Dict[bytes, Tuple[bytes, int]] = {}

    frontier: List[bytes] = [initial_facelets]
    t_start = time.perf_counter()

    # 同步评分: 跟踪 f187 最优
    best_score_187 = -1.0
    best_states_187: List[bytes] = []

    for depth in range(1, 7):
        next_frontier: List[bytes] = []
        new_count = 0

        for state in frontier:
            depth_parent, _, _ = seen[state]
            last_act = seen[state][2]

            for act_idx in range(19):
                # 跳过连续 None
                if act_idx == 18 and last_act == 18:
                    continue
                # 跳过直接逆操作
                inv = INVERSE_CODE.get(act_idx)
                if inv is not None and inv == last_act:
                    continue

                new_state = apply_perm(state, act_idx, perms)

                if new_state not in seen:
                    seen[new_state] = (depth, state, act_idx)
                    parents[new_state] = (state, act_idx)
                    next_frontier.append(new_state)
                    new_count += 1

                    # 评分 vs f187 (置换→颜色转换)
                    matches = 0.0
                    for idx in visible_f187:
                        if aligned_target[idx] != 7 and S0_colors[new_state[idx]] == aligned_target[idx]:
                            matches += 1.0
                    if matches > best_score_187:
                        best_score_187 = matches
                        best_states_187 = [new_state]
                    elif matches == best_score_187:
                        best_states_187.append(new_state)

        frontier = next_frontier
        elapsed = time.perf_counter() - t_start
        cum = len(seen)
        print(f"  depth={depth}: 新增 {new_count:,} / 累计 {cum:,} "
              f"({elapsed:.1f}s, {cum/elapsed:,.0f} states/s)")

    elapsed = time.perf_counter() - t_start
    print(f"\nBFS 完成: {elapsed:.1f}s, {len(seen):,} 唯一状态")

    # ── f187 候选统计 ──
    print(f"\nf187 最优得分: {best_score_187:.0f} / {len(visible_f187)}")
    print(f"f187 最优候选状态数: {len(best_states_187)}")

    # 保存 f187 候选 (含路径) — 转为颜色数组以保持向后兼容
    best_entries = {}
    for state in best_states_187:
        path = reconstruct_path(state, parents, initial_facelets)
        effective = [a for a in path if a != 'None']
        color_state = bytes(S0_colors[s] for s in state)  # 置换→颜色
        best_entries[color_state] = {
            'score': best_score_187,
            'depth': seen[state][0],
            'path': path,
            'effective_actions': len(effective),
        }

    with open(data_dir / 'bfs_best_f187.pkl', 'wb') as f:
        pickle.dump({
            'best_score': best_score_187,
            'num_candidates': len(best_states_187),
            'candidates': best_entries,
        }, f, protocol=5)
    print(f"f187 候选已保存 → bfs_best_f187.pkl")

    # ── 保存全量距离表 (index-based 格式) ──
    print("构建 index-based 表格式...")
    t_save = time.perf_counter()
    N = len(seen)

    # 第一遍: 分配索引 + 填充 states/depths
    state_to_idx: Dict[bytes, int] = {}
    states_arr = np.zeros((N, 54), dtype=np.uint8)
    depths_arr = np.zeros(N, dtype=np.int16)

    for i, (state, (depth, parent, action)) in enumerate(seen.items()):
        state_to_idx[state] = i
        states_arr[i] = np.frombuffer(state, dtype=np.uint8)
        depths_arr[i] = depth

    # 第二遍: 填 parent 索引
    parents_arr = np.full((N, 2), -1, dtype=np.int32)
    for state, (depth, parent, action) in seen.items():
        i = state_to_idx[state]
        parents_arr[i, 1] = action
        if parent is not None:
            parents_arr[i, 0] = state_to_idx[parent]

    # 保存
    np.save(data_dir / 'bfs_parents.npy', parents_arr)
    np.save(data_dir / 'bfs_depth.npy', depths_arr)
    np.save(data_dir / 'bfs_states.npy', states_arr)

    with open(data_dir / 'bfs_index.pkl', 'wb') as f:
        pickle.dump(state_to_idx, f, protocol=5)

    elapsed_save = time.perf_counter() - t_save
    size_mb = lambda p: (data_dir / p).stat().st_size / 1024 / 1024
    print(f"  表已保存 ({elapsed_save:.1f}s):")
    print(f"    bfs_states.npy  : {size_mb('bfs_states.npy'):.0f} MB (置换数组)")
    print(f"    bfs_parents.npy : {size_mb('bfs_parents.npy'):.0f} MB")
    print(f"    bfs_depth.npy   : {size_mb('bfs_depth.npy'):.0f} MB")
    print(f"    bfs_index.pkl   : {size_mb('bfs_index.pkl'):.0f} MB")

    # ── 验证 ──
    print(f"\n验证: BFS 找到 {len(best_states_187)} 个候选 (DFS 找到 152)")
    print(f"如数量一致则 BFS 与 DFS 结果等价.")


if __name__ == "__main__":
    main()
