"""C6 距离表查询 API: 置换运算 + index-based 查表.

核心数学: X = S0 · S1⁻¹ · S2
在 S0=identity 的约定下: X = s1⁻¹ ∘ s2

用法:
    from table_query import load_table, find_path_between
    states, parents, depths, index = load_table()
    dist, path = find_path_between(states, parents, depths, index, idx1, idx2)
"""

import sys
import time
import pickle
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import numpy as np

_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_ROOT))
sys.path.insert(0, str(_ROOT / 'Vedio_beam_search'))

from bfs_search import ALL_ACTIONS, build_action_perms, apply_perm

# ---------------------------------------------------------------------------
# 置换运算
# ---------------------------------------------------------------------------

def inverse_permutation(p: np.ndarray) -> np.ndarray:
    """逆置换: 若 p[i] = j 则 inv[j] = i."""
    inv = np.empty_like(p)
    inv[p] = np.arange(len(p), dtype=p.dtype)
    return inv


def compose_permutations(p1: np.ndarray, p2: np.ndarray) -> np.ndarray:
    """置换复合 p1 ∘ p2: result[i] = p1[p2[i]]."""
    return p1[p2]


def compute_relative_state(s1_perm: np.ndarray, s2_perm: np.ndarray) -> np.ndarray:
    """X = s1⁻¹ ∘ s2 (S0=identity 时的简化)."""
    return compose_permutations(inverse_permutation(s1_perm), s2_perm)


# ---------------------------------------------------------------------------
# 查表 API
# ---------------------------------------------------------------------------

def load_table(data_dir: Optional[Path] = None
               ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Dict[bytes, int]]:
    """加载 C6 表的全部文件."""
    if data_dir is None:
        data_dir = Path(_ROOT) / 'Vedio_beam_search' / 'output' / 'test2'

    states = np.load(data_dir / 'bfs_states.npy')
    parents = np.load(data_dir / 'bfs_parents.npy')
    depths = np.load(data_dir / 'bfs_depth.npy')

    with open(data_dir / 'bfs_index.pkl', 'rb') as f:
        index = pickle.load(f)

    return states, parents, depths, index


def lookup_state(index: Dict[bytes, int], state_bytes: bytes) -> Optional[int]:
    """置换 → 行号, O(1). 未找到返回 None."""
    return index.get(state_bytes)


def reconstruct_path(idx: int, parents: np.ndarray, root_idx: int = 0) -> List[str]:
    """从行号反向重建动作路径 (root → idx)."""
    path: List[str] = []
    cur = idx
    while cur != root_idx:
        parent = int(parents[cur, 0])
        act = int(parents[cur, 1])
        if parent == -1:
            break
        path.append(str(ALL_ACTIONS[act]))
        cur = parent
    path.reverse()
    return path


def find_path_between(states: np.ndarray, parents: np.ndarray,
                      depths: np.ndarray, index: Dict[bytes, int],
                      idx1: int, idx2: int
                      ) -> Optional[Tuple[int, List[str]]]:
    """S1→S2 路径查询.

    1. 计算 X = s1⁻¹ ∘ s2
    2. 查 C6[X] → 若命中, 返回 (distance, path)
    3. 若未命中, 返回 None
    """
    s1_perm = states[idx1]
    s2_perm = states[idx2]

    X = compute_relative_state(s1_perm, s2_perm)
    X_bytes = bytes(X)

    x_idx = lookup_state(index, X_bytes)
    if x_idx is None:
        return None

    distance = int(depths[x_idx])
    path = reconstruct_path(x_idx, parents)
    return distance, path


def apply_sequence_to_perm(state_perm: bytes, sequence: List[str],
                           perms: List[Tuple[int, ...]],
                           action_map: Dict[str, int]) -> bytes:
    """对置换数组应用动作序列, 返回结果置换."""
    cur = state_perm
    for move in sequence:
        cur = apply_perm(cur, action_map[move], perms)
    return cur


# ---------------------------------------------------------------------------
# 基础验证
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    data_dir = Path(_ROOT) / 'Vedio_beam_search' / 'output' / 'test2'

    # ── 加载 ──
    print("加载 C6 表...")
    t0 = time.perf_counter()
    states, parents, depths, index = load_table(data_dir)
    print(f"  已加载: {states.shape[0]:,} 状态 ({time.perf_counter() - t0:.1f}s)")
    print(f"  states  : {states.shape}, dtype={states.dtype}, "
          f"range=[{states.min()}, {states.max()}]")
    print(f"  parents : {parents.shape}, dtype={parents.dtype}")
    print(f"  depths  : {depths.shape}, dtype={depths.dtype}, "
          f"range=[{depths.min()}, {depths.max()}]")
    print(f"  index   : {len(index):,} 条目")

    # ── 验证 1: S0=identity 的深度 ──
    root_bytes = bytes(range(54))
    root_idx = lookup_state(index, root_bytes)
    print(f"\n验证 1: S0 (identity置换) 索引 = {root_idx}, 深度 = {depths[root_idx]}")

    # ── 验证 2: 逆置换运算 ──
    p = np.array([3, 0, 1, 2] + list(range(4, 54)), dtype=np.uint8)
    inv_p = inverse_permutation(p)
    composed = compose_permutations(p, inv_p)
    assert np.array_equal(composed, np.arange(54)), "逆置换运算错误!"
    print("验证 2: 逆置换运算 ✓")

    # ── 验证 3: find_path_between (Prompt/求逆.md 测试用例) ──
    print("\n验证 3: find_path_between (K = [R, U, F'], M = [D, R'])")

    perms = build_action_perms()
    ALL_ACTIONS_STR = [str(a) if a is not None else "None" for a in ALL_ACTIONS]
    action_map = {name: i for i, name in enumerate(ALL_ACTIONS_STR)}

    S0_perm = root_bytes
    K = ["R", "U", "F'"]
    M = ["D", "R'"]

    S1_perm = apply_sequence_to_perm(S0_perm, K, perms, action_map)
    S2_perm = apply_sequence_to_perm(S1_perm, M, perms, action_map)

    idx1 = lookup_state(index, S1_perm)
    idx2 = lookup_state(index, S2_perm)
    print(f"  S1 索引: {idx1}, 深度: {depths[idx1]}")
    print(f"  S2 索引: {idx2}, 深度: {depths[idx2]}")

    # 祖先检查 (快速路径, 用于对比)
    cur = idx2
    ancestor_found = False
    for _ in range(10):
        if cur == idx1:
            ancestor_found = True
            break
        cur = int(parents[cur, 0])
        if cur == -1:
            break
    print(f"  S1 是 S2 在 BFS 树上的祖先: {ancestor_found}")

    # find_path_between
    result = find_path_between(states, parents, depths, index, idx1, idx2)
    if result is not None:
        dist, path = result
        effective = [a for a in path if a != 'None']
        print(f"  X = s1⁻¹ ∘ s2 查表成功!")
        print(f"    距离 = {dist}, 路径 = {' '.join(path)}")
        print(f"    有效动作 = {' '.join(effective)}")
        print(f"    期望 M = {M}, 得到距离 = {dist}, 匹配: {dist == len(M)}")
    else:
        print(f"  X 不在 C6 中 (|M| 可能 > 6 或需要本地 BFS)")

    print("\n全部验证完成.")
