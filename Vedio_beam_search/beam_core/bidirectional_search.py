"""双向束搜索 (Bidirectional Beam Search with Hash Collision).

正向 C6 表 + 逆向 C3 表, 通过 mask 对撞突破 6 步深度限制.
有效深度 = 正向深度 (max 6) + 逆向深度 (max 6).

算法:
  1. 正向: 候选 → C6 投影 → 全知颜色矩阵 fwd_colors
  2. 逆向: target → C3/Cn 投影 → 残缺颜色 bwd_partial
  3. 对撞: mask(bwd_partial) 与 fwd_colors 逐行比对
  4. 联通: fwd_path + reverse_inverse(bwd_path)
"""

import logging
import re as _re
import numpy as np
from typing import Dict, List, Tuple

from engine.move_tables import MOVES

ALL_ACTIONS = ['U', "U'", 'D', "D'", 'R', "R'", 'L', "L'",
               'F', "F'", 'B', "B'", 'M', "M'", 'E', "E'", 'S', "S'", None]
ACTION_IDX = {str(a) if a is not None else 'None': i for i, a in enumerate(ALL_ACTIONS)}

# 动作逆: U↔U', D↔D', etc. None → None
INVERSE_CODE: Dict[int, int] = {}
for i in range(0, 12, 2):
    INVERSE_CODE[i] = i + 1
    INVERSE_CODE[i + 1] = i
for i in range(12, 18, 2):
    INVERSE_CODE[i] = i + 1
    INVERSE_CODE[i + 1] = i
INVERSE_CODE[18] = 18

# 统一约定: M=(R L')  M'=(L' R)  E=(U D')  E'=(D U')  S=(F' B)  S'=(B' F)
SLICE_MOVE_RE = _re.compile(r"^[EMSems]'?$")

Candidate = Tuple[np.ndarray, List[str], int]

logger = logging.getLogger("bidirectional")

# ── 动作置换 (lazy init) ──
_ACTION_PERMS = None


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


def _get_action_perms() -> List[Tuple[int, ...]]:
    global _ACTION_PERMS
    if _ACTION_PERMS is None:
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
        _ACTION_PERMS = perms
    return _ACTION_PERMS


def reconstruct_path(idx: int, parents: np.ndarray, root_idx: int = 0) -> List[str]:
    """从 BFS 树反向重建动作路径 (root → idx)."""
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


def _count_effective(path: List[str]) -> int:
    return sum(1 for a in path if a != 'None')


def bidirectional_expand(
    candidates: List[Candidate],
    target: np.ndarray,
    c6_states: np.ndarray,
    c6_parents: np.ndarray,
    c6_depths: np.ndarray,
    c6_depth_limit: int,
    bwd_states: np.ndarray,
    bwd_parents: np.ndarray,
    bwd_depths: np.ndarray,
    bwd_depth_limit: int,
) -> List[Candidate]:
    """双向展开, 返回去重后的候选列表 (按深度排序).

    Args:
        candidates: 当前候选列表 [(colors_54, path, depth_from_s0)]
        target: 观测帧颜色数组 (54,) uint8, UNKNOWN=7
        c6_*: C6 表, c6_depth_limit: 正向最大深度
        bwd_*: 逆向表, bwd_depth_limit: 逆向最大深度
    """
    # 过滤深度
    c6_mask = c6_depths <= c6_depth_limit
    c6_f_states = c6_states[c6_mask]
    c6_f_idx = np.where(c6_mask)[0]

    bwd_mask = bwd_depths <= bwd_depth_limit
    bwd_f_states = bwd_states[bwd_mask]
    bwd_f_idx = np.where(bwd_mask)[0]

    logger.debug(f"双向展开: fwd={len(c6_f_idx):,} states (depth≤{c6_depth_limit}), "
                 f"bwd={len(bwd_f_idx):,} states (depth≤{bwd_depth_limit}), "
                 f"candidates={len(candidates)}")

    merged: Dict[bytes, Candidate] = {}
    total_bwd_checked = 0
    total_collisions = 0

    for ci, (prev_colors, prev_path, prev_depth) in enumerate(candidates):
        prev_colors = np.asarray(prev_colors, dtype=np.uint8)

        # 正向: 候选 → C6 投影 → (N_fwd, 54) 全知颜色
        fwd_colors = prev_colors[c6_f_states]

        cand_collisions = 0
        cand_bwd_checked = 0

        # 逆向驱动: 遍历每个逆向中间状态
        for bwd_local, bwd_all_idx in enumerate(bwd_f_idx):
            bwd_perm = bwd_f_states[bwd_local]
            bwd_partial = target[bwd_perm]

            mask = bwd_partial != 7
            n_known_bwd = int(mask.sum())
            if n_known_bwd == 0:
                continue

            cand_bwd_checked += 1
            total_bwd_checked += 1

            # 向量化: 所有正向状态 vs 当前逆向状态
            matches = np.all(fwd_colors[:, mask] == bwd_partial[mask], axis=1)
            hit_local = np.where(matches)[0]

            if len(hit_local) == 0:
                continue

            # 逆向路径 (identity → bwd_perm)
            bwd_path_raw = reconstruct_path(int(bwd_all_idx), bwd_parents)
            bwd_inverted = _invert_path(bwd_path_raw)
            bwd_dist = _count_effective(bwd_path_raw)

            for lidx in hit_local:
                fwd_all_idx = c6_f_idx[lidx]
                fwd_path = reconstruct_path(int(fwd_all_idx), c6_parents)
                fwd_dist = _count_effective(fwd_path)

                logger.debug(f"    碰撞: bwd_raw={bwd_path_raw} → "
                             f"bwd_inv={bwd_inverted}  "
                             f"fwd={fwd_path[-3:]}  dist={fwd_dist}+{bwd_dist}")

                full_path = prev_path + fwd_path + bwd_inverted
                full_depth = prev_depth + fwd_dist + bwd_dist

                # 碰撞态 → 目标帧: 应用 bwd_inverted
                full_colors = fwd_colors[lidx].copy()
                action_perms = _get_action_perms()
                for move_name in bwd_inverted:
                    if move_name != 'None':
                        p = action_perms[ACTION_IDX[move_name]]
                        full_colors = np.array([full_colors[pi] for pi in p], dtype=np.uint8)

                key = bytes(full_colors)
                if key not in merged or full_depth < merged[key][2]:
                    merged[key] = (full_colors, full_path, full_depth)

                cand_collisions += 1
                total_collisions += 1

        logger.debug(f"  cand[{ci}]: depth={prev_depth} prev_path={prev_path[-3:] if prev_path else '[]'} "
                     f"→ fwd={len(c6_f_idx):,} states, "
                     f"bwd_checked={cand_bwd_checked}, collisions={cand_collisions}")

    logger.debug(f"  合并: {len(merged)} unique, {total_bwd_checked} bwd checks, "
                 f"{total_collisions} collisions")

    return sorted(merged.values(), key=lambda x: x[2])


def _invert_path(path: List[str]) -> List[str]:
    """逆向路径转换: 倒序 + 动作求逆."""
    result = []
    for a in reversed(path):
        if a == 'None':
            result.append('None')
        else:
            act_idx = ACTION_IDX[a]
            inv_idx = INVERSE_CODE[act_idx]
            inv_name = str(ALL_ACTIONS[inv_idx]) if ALL_ACTIONS[inv_idx] is not None else 'None'
            result.append(inv_name)
    return result
