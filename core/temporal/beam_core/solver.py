"""C6 表分层束搜索核心: per-candidate 颜色投影 + 深度过滤 + 双向回退。

从 beam_search_hierarchical 提取, 独立于交互界面和脚本。
"""

import re
import time
import pickle
import logging
from pathlib import Path
from typing import Dict, List, Tuple, Optional, Callable

import numpy as np

from core.temporal.engine.move_tables import MOVES
from core.temporal.engine.cube_state import CubeStateEngine
from core.temporal.beam_core.beam_search import (
    align_observed_to_standard,
    compute_visible_facelets,
    swap_d_rows,
    UNKNOWN,
    GEO_FACE_OF_CENTER,
    FACE_START as GEO_FACE_START,
    VIRT_COLOR_TO_FACE,
)
from core.temporal.beam_core.table_store import load_table, reconstruct_path
from core.temporal.beam_core.bidirectional_search import bidirectional_expand
from core.shared import FACELET_TO_FACE

# 19 动作集 (12 面 + 6 中层 + None)
ALL_ACTIONS = ['U', "U'", 'D', "D'", 'R', "R'", 'L', "L'",
               'F', "F'", 'B', "B'", 'M', "M'", 'E', "E'", 'S', "S'", None]
SLICE_MOVE_RE = re.compile(r"^[EMSems]'?$")

# 候选类型
Candidate = Tuple[np.ndarray, List[str], int]  # (colors_54, path, depth)

logger = logging.getLogger("solver")


# ── 动作置换表 ──────────────────────────────────────────

def _resolve_slice(move: str):
    base = move[0].upper()
    if base == 'M':
        return (["L'", 'R'], None) if "'" in move else (['R', "L'"], None)
    elif base == 'E':
        return (['D', "U'"], None) if "'" in move else (['U', "D'"], None)
    elif base == 'S':
        return (["F'", 'B'], None) if "'" in move else (["B'", 'F'], None)
    raise ValueError(move)


def _build_single_perm(move_name: str):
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


def build_action_perms():
    """返回 19 个置换 tuple, perms[act_idx] = 54 面元的置换。"""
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


def apply_perm(facelets: bytes, act_idx: int, perms: List[tuple]) -> bytes:
    p = perms[act_idx]
    return bytes(facelets[p[i]] for i in range(54))


# ── 打乱 → S0 ────────────────────────────────────────────

def expand_scramble(scramble_str: str) -> List[str]:
    """L2 U B2 D' → ['L','L','U','B','B',\"D'\",...]"""
    expanded = []
    for token in scramble_str.split():
        m = re.match(r"^([UDLRFB])(2|)'?$", token)
        if not m:
            raise ValueError(f"未知动作: {token}")
        base, double = m.group(1), m.group(2)
        suffix = "'" if token.endswith("'") else ''
        move = base + suffix
        expanded.append(move)
        if double == '2':
            expanded.append(move)
    return expanded


def scramble_to_s0(scramble_str: str) -> np.ndarray:
    """打乱公式 → S0 颜色表示 (54 元素, 值 0-5, 7=UNKNOWN)."""
    perms = build_action_perms()
    action_map = {str(a) if a is not None else 'None': i
                  for i, a in enumerate(ALL_ACTIONS)}
    expanded = expand_scramble(scramble_str)
    cur = bytes(range(54))
    for move in expanded:
        cur = apply_perm(cur, action_map[move], perms)
    s0_perm = np.array(list(cur), dtype=np.uint8)
    assert sorted(s0_perm) == list(range(54)), "S0 不是有效置换!"
    solved_colors = CubeStateEngine.solved().get_all_facelets()
    s0_colors = np.array([solved_colors[p] for p in s0_perm], dtype=np.uint8)
    return s0_colors


# ── 观测加载 ──────────────────────────────────────────────

def load_observation(pkl_dir: Path, frame_id: int, *, ignore_ro: bool = False):
    """加载 PKL 帧, 返回 (target, visible) in WCA standard coordinates.

    优先加载用户修正版 f{frame_id}_data_user.pkl, 其次原始版。

    ignore_ro=True: 将 Red(4)/Orange(5) 全部替换为 UNKNOWN, 不修改磁盘上的 PKL。
    """
    user_pkl = pkl_dir / f'f{frame_id}_data_user.pkl'
    pkl_path = user_pkl if user_pkl.exists() else pkl_dir / f'f{frame_id}_data.pkl'
    is_user = user_pkl.exists()
    with open(pkl_path, 'rb') as f:
        obs = pickle.load(f)
    colors = obs['colors_array']

    # 用户修正版 PKL 已经是对齐过的, 无需再次对齐
    if is_user or obs.get('user_modified'):
        aligned = list(colors)
    else:
        aligned = swap_d_rows(align_observed_to_standard(colors))

    if ignore_ro:
        aligned = [UNKNOWN if c in (4, 5) else c for c in aligned]

    geo_to_std: Dict[str, str] = {}
    for center_idx, geo_face in GEO_FACE_OF_CENTER.items():
        oc = aligned[center_idx]
        if oc == UNKNOWN:
            continue
        std_face = VIRT_COLOR_TO_FACE.get(oc)
        if std_face is not None:
            geo_to_std[geo_face] = std_face

    rvec = obs.get('rvec')
    if rvec is not None:
        rvec_ = rvec.reshape(3, 1).astype(np.float64)
        geo_visible = compute_visible_facelets(rvec_)
    else:
        geo_visible = [i for i, c in enumerate(aligned) if c != UNKNOWN]
    target = np.array(aligned, dtype=np.uint8)

    visible = []
    for vi in geo_visible:
        geo_face = FACELET_TO_FACE[vi]
        local_i = vi - GEO_FACE_START[geo_face]
        std_face = geo_to_std.get(geo_face)
        if std_face is not None:
            visible.append(GEO_FACE_START[std_face] + local_i)
    if not visible:
        visible = [i for i, c in enumerate(target) if c != UNKNOWN]

    return target, visible


# ── 查表搜索核心 ──────────────────────────────────────────

def filter_by_depth(states: np.ndarray, depths: np.ndarray,
                    depth_limit: int) -> Tuple[np.ndarray, np.ndarray]:
    """过滤 C6 表: 仅保留深度 ≤ depth_limit 的状态。

    Returns: (filtered_states, depth_mask) where depth_mask is (N,) bool.
    """
    depth_mask = depths <= depth_limit
    return states[depth_mask], depth_mask


def expand_candidates(
    candidates: List[Candidate],
    filtered_states: np.ndarray,
    depth_mask: np.ndarray,
    parents: np.ndarray,
    target: np.ndarray,
    visible: List[int],
    n_known: int,
) -> List[Candidate]:
    """对每个候选独立做 C6 颜色投影, 保留所有无矛盾结果, bytes 去重。

    "无矛盾": 候选可见面元中已知颜色全部匹配。
    """
    merged: Dict[bytes, Candidate] = {}
    full_indices = np.where(depth_mask)[0]

    for prev_colors, prev_path, prev_depth in candidates:
        prev_colors = np.asarray(prev_colors, dtype=np.uint8)
        colors = prev_colors[filtered_states]           # (M, 54)
        vis_colors = colors[:, visible]
        vis_target = target[visible]
        matches = (vis_target != 7) & (vis_colors == vis_target)
        scores = matches.sum(axis=1).astype(np.int32)

        hit_mask = scores == n_known
        hit_filtered_idx = np.where(hit_mask)[0]

        for fidx in hit_filtered_idx:
            full_idx = full_indices[fidx]
            step_path = reconstruct_path(int(full_idx), parents)
            step_dist = len([a for a in step_path if a != 'None'])
            new_colors = colors[int(fidx)].copy()
            full_path = prev_path + step_path
            full_depth = prev_depth + step_dist
            key = bytes(new_colors)
            if key not in merged or full_depth < merged[key][2]:
                merged[key] = (new_colors, full_path, full_depth)

    return sorted(merged.values(), key=lambda x: x[2])


# 回调类型: review_callback(frame_id, frame_list, pkl_dir, reason, context) → dict
#   context: {'last_successful', 'gap', 'n_known', 'n_vis', ...}
#   返回: {'action': 'save'|'skip'|'quit', 'modified_frame_id': int|None}
ReviewCallback = Callable[[int, List[int], Path, str, dict], dict]


def run_table_search(
    pkl_dir: Path,
    table_dir: Path,
    scramble_str: str,
    s0_frame_id: int,
    frame_list: List[int],
    *,
    review_callback: Optional[ReviewCallback] = None,
    max_depth: int = 7,
    max_gap: int = 80,
    steps_per_move_fast: int = 5,
    steps_per_move_slow: int = 10,
    fast_threshold: int = 800,
    ignore_ro: bool = False,
) -> dict:
    """分层束搜索主循环。

    Args:
        pkl_dir: PKL 文件目录 (含 frame_index.txt)。
        table_dir: C6/C3 表目录。
        scramble_str: WCA 打乱公式字符串。
        s0_frame_id: 打乱状态对应帧号。
        frame_list: 待处理帧 ID 列表 (已排序, 仅含 s0_frame_id 之后的帧)。
        review_callback: 人工介入回调, None 则自动跳过问题帧。
        max_depth: 单帧最大搜索深度 (超过则不搜, 转而触发人工介入)。
        max_gap: 累积 gap 上限, 超过则中止。
        steps_per_move_fast: 手速快时的每步帧数估计 (用于 frame_id > fast_threshold)。
        steps_per_move_slow: 手速慢时。
        fast_threshold: 快/慢速分界帧号。

    Returns:
        dict with keys: candidates, stats, last_frame_id, n_hit, n_skip, solved.
    """
    t0 = time.perf_counter()
    results = {
        'candidates': [],
        'stats': [],
        'last_frame_id': s0_frame_id,
        'n_hit': 0,
        'n_skip': 0,
        'solved': False,
    }

    # ── S0 ──
    logger.info(f"打乱公式: {scramble_str}")
    S0_colors = scramble_to_s0(scramble_str)
    logger.info(f"S0: {list(S0_colors)}")

    # ── 加载 C6 表 ──
    logger.info("加载 C6 表...")
    states, parents, depths, index = load_table(table_dir)
    logger.info(f"C6: {states.shape[0]:,} states, depth=[{depths.min()}, {depths.max()}]")

    # ── 加载 C3 表 ──
    bwd_states = np.load(table_dir / "bfs_c3_states.npy")
    bwd_parents = np.load(table_dir / "bfs_c3_parents.npy")
    bwd_depths = np.load(table_dir / "bfs_c3_depth.npy")
    logger.info(f"C3: {bwd_states.shape[0]:,} states, depth=[{bwd_depths.min()}, {bwd_depths.max()}]")

    candidates: List[Candidate] = [(S0_colors.copy(), [], 0)]
    last_frame_id = s0_frame_id
    stats = []

    logger.info(f"{'='*60}")
    logger.info(f"分层束搜索: S0=f{last_frame_id}, {len(frame_list)} 帧, max_depth={max_depth}")
    logger.info(f"{'='*60}")

    for fi, frame_id in enumerate(frame_list):
        gap = frame_id - last_frame_id
        spm = steps_per_move_fast if frame_id > fast_threshold else steps_per_move_slow
        raw_limit = gap // spm + 1
        depth_limit = min(raw_limit, max_depth)
        t_step = time.perf_counter()

        target, visible = load_observation(pkl_dir, frame_id, ignore_ro=ignore_ro)
        n_vis = len(visible)
        n_known = int((target[visible] != 7).sum())

        if n_known == 0:
            logger.warning(f"f{frame_id:>4d}  gap={gap}  → 无已知面元, 跳过")
            stats.append({'frame': frame_id, 'gap': gap, 'hit': False,
                          'visible': n_vis, 'known': n_known,
                          'time': time.perf_counter() - t_step})
            results['n_skip'] += 1
            continue

        # ── 搜索 ──
        capped = raw_limit > max_depth
        if depth_limit <= 6:
            filtered_states, depth_mask = filter_by_depth(states, depths, depth_limit)
            new_candidates = expand_candidates(
                candidates, filtered_states, depth_mask, parents,
                target, visible, n_known)
            mode = f"depth≤{depth_limit}" + (" [capped]" if capped else "")
        else:
            new_candidates = None
            tried_modes = []
            t_bwd = time.perf_counter()
            for fwd_d in range(min(6, max(1, depth_limit - 3)), 7):
                bwd_d = min(3, depth_limit - fwd_d)
                if bwd_d <= 0:
                    continue
                new_candidates = bidirectional_expand(
                    candidates, target,
                    states, parents, depths, fwd_d,
                    bwd_states, bwd_parents, bwd_depths, bwd_d)
                tried_modes.append(f"fwd≤{fwd_d}+bwd≤{bwd_d}")
                if new_candidates:
                    break
            mode = "→".join(tried_modes) + (" [capped]" if capped else "")
            bwd_time = time.perf_counter() - t_bwd
            if bwd_time > 10:
                logger.info(f"  双向搜索耗时: {bwd_time:.1f}s, tried={tried_modes}")

        step_time = time.perf_counter() - t_step

        if new_candidates:
            candidates = new_candidates
            last_frame_id = frame_id
            depths_range = sorted(set(d for _, _, d in candidates))
            shortest = ' '.join(a for a in candidates[0][1] if a != 'None')
            logger.info(f"f{frame_id:>4d}  ✓  gap={gap}  {mode}  "
                        f"cands={len(candidates)}  vis={n_vis}  known={n_known}  ({step_time:.2f}s)")
            logger.info(f"  depths={depths_range[:5]}  shortest={shortest}")
            stats.append({'frame': frame_id, 'gap': gap, 'hit': True,
                          'candidates': len(new_candidates),
                          'visible': n_vis, 'known': n_known, 'time': step_time})
            results['n_hit'] += 1
        else:
            logger.warning(f"f{frame_id:>4d}  ✗  gap={gap}  {mode}  "
                           f"vis={n_vis}  known={n_known}  ({step_time:.2f}s)  table hit=0")
            new_stats = {'frame': frame_id, 'gap': gap, 'hit': False,
                         'visible': n_vis, 'known': n_known, 'time': step_time}
            results['n_skip'] += 1

            # ── R/O 回退: hit=0 时重试, 将 Red(4)/Orange(5) 视为 UNKNOWN ──
            if not ignore_ro:
                t_ro = time.perf_counter()
                target_ro, visible_ro = load_observation(pkl_dir, frame_id, ignore_ro=True)
                n_vis_ro = len(visible_ro)
                n_known_ro = int((target_ro[visible_ro] != 7).sum())
                if n_known_ro > 0 and n_known_ro != n_known:
                    if depth_limit <= 6:
                        filtered_states, depth_mask = filter_by_depth(states, depths, depth_limit)
                        new_candidates_ro = expand_candidates(
                            candidates, filtered_states, depth_mask, parents,
                            target_ro, visible_ro, n_known_ro)
                    else:
                        new_candidates_ro = bidirectional_expand(
                            candidates, target_ro,
                            fwd_states_np, parents, depths, min(6, depth_limit),
                            bwd_states, bwd_parents, bwd_depths, min(3, depth_limit - 6))
                    ro_time = time.perf_counter() - t_ro
                    if new_candidates_ro:
                        new_candidates = new_candidates_ro
                        candidates = new_candidates
                        last_frame_id = frame_id
                        depths_range = sorted(set(d for _, _, d in candidates))
                        shortest = ' '.join(a for a in candidates[0][1] if a != 'None')
                        logger.info(f"  → R/O回退命中: {len(candidates)} cands ({ro_time:.2f}s)")
                        logger.info(f"  depths={depths_range[:5]}  shortest={shortest}")
                        new_stats = {'frame': frame_id, 'gap': gap, 'hit': True,
                                     'candidates': len(new_candidates),
                                     'visible': n_vis_ro, 'known': n_known_ro,
                                     'time': step_time + ro_time, 'ro_retry': True}
                        results['n_hit'] += 1
                        results['n_skip'] -= 1
                if not new_candidates:
                    logger.info(f"  → R/O回退未命中 (known: {n_known}→{n_known_ro})")

            stats.append(new_stats)

            if new_candidates:
                continue

            # ── 人工介入: 仅当下一帧即将不可达时触发 ──
            if review_callback is not None:
                next_fid = frame_list[fi + 1] if fi + 1 < len(frame_list) else None
                if next_fid is not None:
                    next_spm = steps_per_move_fast if next_fid > fast_threshold else steps_per_move_slow
                    next_gap = next_fid - last_frame_id
                    max_reach = next_spm * max_depth
                else:
                    next_gap = None
                    max_reach = None

                trigger = (next_gap is None) or (next_gap > max_reach)
                if trigger:
                    reason_msg = ("最后一帧" if next_gap is None
                                  else f"next_gap={next_gap} > max_reach={max_reach}")
                    logger.warning(f"  → 触发人工介入 ({reason_msg})")
                    ctx = {'last_successful': last_frame_id, 'gap': gap,
                           'next_gap': next_gap, 'max_reach': max_reach,
                           'n_known': n_known, 'n_vis': n_vis}
                    result = review_callback(frame_id, frame_list, pkl_dir, "no_table_hit", ctx)
                    if result.get('action') == 'save':
                        modified_fid = result.get('modified_frame_id') or frame_id
                        target, visible = load_observation(pkl_dir, modified_fid)
                        n_vis = len(visible)
                        n_known = int((target[visible] != 7).sum())
                        retry_gap = modified_fid - last_frame_id
                        retry_spm = steps_per_move_fast if modified_fid > fast_threshold else steps_per_move_slow
                        retry_limit = min(retry_gap // retry_spm + 1, max_depth)
                        if retry_limit <= 6:
                            filtered_states, depth_mask = filter_by_depth(states, depths, retry_limit)
                            new_candidates = expand_candidates(
                                candidates, filtered_states, depth_mask, parents,
                                target, visible, n_known)
                        else:
                            new_candidates = bidirectional_expand(
                                candidates, target,
                                states, parents, depths, 6,
                                bwd_states, bwd_parents, bwd_depths, 3)
                        if new_candidates:
                            candidates = new_candidates
                            last_frame_id = modified_fid
                            logger.info(f"  → 修正后命中: {len(candidates)} cands")
                            stats.append({'frame': frame_id, 'gap': gap, 'hit': True,
                                          'candidates': len(new_candidates),
                                          'visible': n_vis, 'known': n_known,
                                          'time': time.perf_counter() - t_step})
                            results['n_hit'] += 1
                            continue
                        else:
                            logger.warning("  → 修正后仍无命中")
                    elif result.get('action') == 'quit':
                        logger.info("用户退出搜索")
                        break

            results['n_skip'] += 1

            # 累积 gap 检查
            cumulative_gap = frame_id - last_frame_id
            if cumulative_gap > max_gap:
                logger.error(f"累积 gap={cumulative_gap} > {max_gap}, 搜索中止")
                break

    # ── 汇总 ──
    results['candidates'] = candidates
    results['stats'] = stats
    results['last_frame_id'] = last_frame_id

    # 检查是否复原
    SOLVED = np.array(CubeStateEngine.solved().get_all_facelets(), dtype=np.uint8)
    for colors, path, depth in candidates:
        if np.array_equal(np.asarray(colors, dtype=np.uint8), SOLVED):
            eff = ' '.join(a for a in path if a != 'None')
            logger.info(f"求解正确! depth={depth}  [{eff}]")
            results['solved'] = True
            break

    logger.info(f"搜索完成: {results['n_hit']} hit, {results['n_skip']} skip, "
                f"{len(candidates)} cands, solved={results['solved']} "
                f"({time.perf_counter() - t0:.1f}s)")

    return results
