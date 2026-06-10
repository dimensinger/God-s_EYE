"""构建 C3 距离表 (depth≤3), 用于双向树搜索的逆向展开.

复用 bfs_search.py 的 BFS 逻辑, 仅改 depth 上限为 3.
约 3,000 状态, 瞬间完成.

产出 (保存到 output/test2/):
  - bfs_states_c3.npy
  - bfs_parents_c3.npy
  - bfs_depth_c3.npy
  - bfs_index_c3.pkl
"""

import sys, time, pickle, re as _re
from pathlib import Path
from typing import Dict, List, Tuple
import numpy as np

_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_ROOT))
sys.path.insert(0, str(_ROOT / "Vedio_beam_search"))

from engine.move_tables import MOVES

ALL_ACTIONS = ['U', "U'", 'D', "D'", 'R', "R'", 'L', "L'",
               'F', "F'", 'B', "B'", 'M', "M'", 'E', "E'", 'S', "S'", None]
SLICE_MOVE_RE = _re.compile(r"^[EMSems]'?$")

INVERSE_CODE: Dict[int, int] = {}
for i in range(0, 12, 2):
    INVERSE_CODE[i] = i + 1
    INVERSE_CODE[i + 1] = i
for i in range(12, 18, 2):
    INVERSE_CODE[i] = i + 1
    INVERSE_CODE[i + 1] = i
INVERSE_CODE[18] = 18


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
    p = perms[act_idx]
    return bytes(facelets[p[i]] for i in range(54))


def main(max_depth: int = 3):
    data_dir = Path(_ROOT) / "Vedio_beam_search" / "output" / "test2"
    out_prefix = "bfs_c3" if max_depth == 3 else f"bfs_c{max_depth}"

    initial_facelets = bytes(range(54))
    perms = build_action_perms()

    print(f"构建 C{max_depth} 表...")
    t_start = time.perf_counter()

    seen: Dict[bytes, Tuple[int, bytes, int]] = {initial_facelets: (0, initial_facelets, -1)}
    parents: Dict[bytes, Tuple[bytes, int]] = {}
    frontier: List[bytes] = [initial_facelets]

    for depth in range(1, max_depth + 1):
        next_frontier: List[bytes] = []
        new_count = 0
        for state in frontier:
            _, _, last_act = seen[state]
            for act_idx in range(19):
                if act_idx == 18 and last_act == 18:
                    continue
                inv = INVERSE_CODE.get(act_idx)
                if inv is not None and inv == last_act:
                    continue
                new_state = apply_perm(state, act_idx, perms)
                if new_state not in seen:
                    seen[new_state] = (depth, state, act_idx)
                    parents[new_state] = (state, act_idx)
                    next_frontier.append(new_state)
                    new_count += 1
        frontier = next_frontier
        cum = len(seen)
        elapsed = time.perf_counter() - t_start
        print(f"  depth={depth}: +{new_count:,} = {cum:,} total ({elapsed:.1f}s)")

    elapsed = time.perf_counter() - t_start
    print(f"C{max_depth} 完成: {len(seen):,} 状态 ({elapsed:.1f}s)")

    # Index-based 格式
    N = len(seen)
    state_to_idx: Dict[bytes, int] = {}
    states_arr = np.zeros((N, 54), dtype=np.uint8)
    depths_arr = np.zeros(N, dtype=np.int16)
    for i, (state, (depth, _, _)) in enumerate(seen.items()):
        state_to_idx[state] = i
        states_arr[i] = np.frombuffer(state, dtype=np.uint8)
        depths_arr[i] = depth

    parents_arr = np.full((N, 2), -1, dtype=np.int32)
    for state, (_, parent, action) in seen.items():
        i = state_to_idx[state]
        parents_arr[i, 1] = action
        parents_arr[i, 0] = state_to_idx[parent] if parent != state else -1

    np.save(data_dir / f"{out_prefix}_states.npy", states_arr)
    np.save(data_dir / f"{out_prefix}_parents.npy", parents_arr)
    np.save(data_dir / f"{out_prefix}_depth.npy", depths_arr)
    with open(data_dir / f"{out_prefix}_index.pkl", "wb") as f:
        pickle.dump(state_to_idx, f, protocol=5)

    for fn in [f"{out_prefix}_states.npy", f"{out_prefix}_parents.npy",
               f"{out_prefix}_depth.npy", f"{out_prefix}_index.pkl"]:
        mb = (data_dir / fn).stat().st_size / 1024 / 1024
        print(f"  {fn}: {mb:.1f} MB")

    # 验证: identity 在 index 0
    idx0 = state_to_idx.get(initial_facelets)
    print(f"  identity idx={idx0}, depth={depths_arr[idx0]}")


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--depth", type=int, default=3)
    args = p.parse_args()
    main(args.depth)
