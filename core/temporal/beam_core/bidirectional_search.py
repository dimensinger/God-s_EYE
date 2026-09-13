"""双向束搜索 (Bidirectional Beam Search with Hash Collision).

正向 C6 表 + 逆向 C3 表, 通过 mask 对撞突破 6 步深度限制.
有效深度 = 正向深度 (max 6) + 逆向深度 (max 3).

优化点:
  1. 列按需计算: 只取 c6_f_states[:, pos] 单列, 不建完整 (M,54) 矩阵
  2. 逆向信息预计算: target[bwd_perm]/mask/路径 只算一次
  3. 按 (pos_a, val_a) 分组: 首列布尔过滤共享, 避免逐 bwd 重复建大数组
"""

import logging
import re as _re
import numpy as np
from typing import Dict, List, Tuple
from collections import defaultdict

from core.temporal.engine.move_tables import MOVES

ALL_ACTIONS = ['U', "U'", 'D', "D'", 'R', "R'", 'L', "L'",
               'F', "F'", 'B', "B'", 'M', "M'", 'E', "E'", 'S', "S'", None]
ACTION_IDX = {str(a) if a is not None else 'None': i for i, a in enumerate(ALL_ACTIONS)}

INVERSE_CODE: Dict[int, int] = {}
for i in range(0, 12, 2):
    INVERSE_CODE[i] = i + 1
    INVERSE_CODE[i + 1] = i
for i in range(12, 18, 2):
    INVERSE_CODE[i] = i + 1
    INVERSE_CODE[i + 1] = i
INVERSE_CODE[18] = 18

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


# ── 逆向状态预计算结构 ──
# (bwd_all_idx, bwd_partial, mask, mask_pos, n_known, bwd_inverted, bwd_dist)
BwdInfo = Tuple[int, np.ndarray, np.ndarray, np.ndarray, int, List[str], int]


def _precompute_bwd_info(
    bwd_f_states: np.ndarray,
    bwd_f_idx: np.ndarray,
    target: np.ndarray,
    bwd_parents: np.ndarray,
) -> List[BwdInfo]:
    """预计算逆向信息, 只做一次 (per frame)."""
    info_list: List[BwdInfo] = []
    for bwd_local, bwd_all_idx in enumerate(bwd_f_idx):
        bwd_perm = bwd_f_states[bwd_local]
        bwd_partial = target[bwd_perm]
        mask = bwd_partial != 7
        n_known = int(mask.sum())
        if n_known < 2:
            continue  # 已知面元太少, 无法有效过滤
        mask_pos = np.where(mask)[0]
        bwd_path_raw = reconstruct_path(int(bwd_all_idx), bwd_parents)
        bwd_inverted = _invert_path(bwd_path_raw)
        bwd_dist = _count_effective(bwd_path_raw)
        info_list.append((int(bwd_all_idx), bwd_partial, mask, mask_pos,
                          n_known, bwd_inverted, bwd_dist))
    return info_list


def _process_candidate(
    prev_colors: np.ndarray,
    prev_path: List[str],
    prev_depth: int,
    c6_f_states: np.ndarray,
    c6_f_idx: np.ndarray,
    c6_parents: np.ndarray,
    bwd_info_list: List[BwdInfo],
) -> Dict[bytes, Candidate]:
    """对单个候选做双向碰撞, 返回此候选产出的 merged dict.

    核心优化: 按 (pos_a, val_a) 分组逆向状态, 每组的首列布尔过滤只算一次.
    """
    merged: Dict[bytes, Candidate] = {}

    # 按 (pos_a, val_a) 分组
    groups: Dict[Tuple[int, int], List[BwdInfo]] = defaultdict(list)
    for info in bwd_info_list:
        _, bwd_partial, _, mask_pos, n_known, _, _ = info
        pos_a = int(mask_pos[0])
        val_a = int(bwd_partial[pos_a])
        groups[(pos_a, val_a)].append(info)

    # 列缓存: pos → prev_colors[c6_f_states[:, pos]]
    col_cache: Dict[int, np.ndarray] = {}

    for (pos_a, val_a), group in groups.items():
        # 首列过滤: 只取一列, 建一次布尔数组
        if pos_a not in col_cache:
            col_cache[pos_a] = prev_colors[c6_f_states[:, pos_a]]
        col_a = col_cache[pos_a]
        survivors_a = col_a == val_a  # (M,) bool
        surv_idx_a = np.where(survivors_a)[0]

        if len(surv_idx_a) == 0:
            continue

        for info in group:
            (bwd_all_idx, bwd_partial, mask, mask_pos,
             n_known, bwd_inverted, bwd_dist) = info

            pos_b = int(mask_pos[1])
            val_b = int(bwd_partial[pos_b])

            # 次列过滤: 只在 survivors_a 上做
            if pos_b not in col_cache:
                col_cache[pos_b] = prev_colors[c6_f_states[:, pos_b]]
            col_b_subset = col_cache[pos_b][surv_idx_a]
            survivors_b = col_b_subset == val_b
            surv_idx = surv_idx_a[np.where(survivors_b)[0]]

            if len(surv_idx) == 0:
                continue

            # 完整 mask 比对 (仅当 n_known > 2)
            if n_known > 2:
                fwd_subset = prev_colors[c6_f_states[surv_idx]]  # (S, 54)
                sub_matches = np.all(fwd_subset[:, mask] == bwd_partial[mask], axis=1)
                hit_local = surv_idx[np.where(sub_matches)[0]]
            else:
                hit_local = surv_idx

            if len(hit_local) == 0:
                continue

            # 路径重建 (仅对命中的)
            for lidx in hit_local:
                fwd_all_idx = c6_f_idx[lidx]
                fwd_path = reconstruct_path(int(fwd_all_idx), c6_parents)
                fwd_dist = _count_effective(fwd_path)

                full_path = prev_path + fwd_path + bwd_inverted
                full_depth = prev_depth + fwd_dist + bwd_dist

                # 碰撞态颜色 = fwd_colors[lidx] 再应用 bwd_inverted
                full_colors = prev_colors[c6_f_states[lidx]].copy()
                action_perms = _get_action_perms()
                for move_name in bwd_inverted:
                    if move_name != 'None':
                        p = action_perms[ACTION_IDX[move_name]]
                        full_colors = np.array([full_colors[pi] for pi in p], dtype=np.uint8)

                key = bytes(full_colors)
                if key not in merged or full_depth < merged[key][2]:
                    merged[key] = (full_colors, full_path, full_depth)

    return merged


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

    # 预计算逆向信息 (只做一次)
    bwd_info_list = _precompute_bwd_info(bwd_f_states, bwd_f_idx,
                                         target, bwd_parents)
    if not bwd_info_list:
        logger.debug("  无不满足 n_known≥2 的逆向状态")
        return []

    # 全局合并 (跨候选去重)
    global_merged: Dict[bytes, Candidate] = {}

    for ci, (prev_colors, prev_path, prev_depth) in enumerate(candidates):
        prev_colors = np.asarray(prev_colors, dtype=np.uint8)

        cand_merged = _process_candidate(
            prev_colors, prev_path, prev_depth,
            c6_f_states, c6_f_idx, c6_parents,
            bwd_info_list)

        logger.debug(f"  cand[{ci}]: depth={prev_depth} "
                     f"prev_path={prev_path[-3:] if prev_path else '[]'} "
                     f"→ {len(cand_merged)} hits")

        for key, val in cand_merged.items():
            if key not in global_merged or val[2] < global_merged[key][2]:
                global_merged[key] = val

    logger.debug(f"  合并: {len(global_merged)} unique, "
                 f"{len(bwd_info_list)} bwd active (n_known≥2)")

    return sorted(global_merged.values(), key=lambda x: x[2])
