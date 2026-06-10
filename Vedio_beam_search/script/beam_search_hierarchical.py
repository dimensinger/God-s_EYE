"""分层束搜索: 按帧间隔动态选深度, 严格遵循设计文档算法.

设计核心:
  - S0 = 首帧打乱状态 (全知位置表示), 从打乱公式生成
  - 帧间深度 N = gap // 10 + 1 (clamped to 6)
  - C6 表按深度过滤后投影, 只保留无矛盾候选
  - 每帧从当前候选集合独立传播

用法:
    python Vedio_beam_search/script/beam_search_hierarchical.py
"""

import sys
import re
import time
import pickle
import logging
from pathlib import Path
from typing import Dict, List, Tuple, Optional
import numpy as np

_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_ROOT))
sys.path.insert(0, str(_ROOT / "Vedio_beam_search"))

from engine.move_tables import MOVES
from beam_core.beam_search import (
    align_observed_to_standard,
    compute_visible_facelets,
    swap_d_rows,
    UNKNOWN,
    GEO_FACE_OF_CENTER,
    FACE_START as GEO_FACE_START,
    VIRT_COLOR_TO_FACE,
)
from table_query import load_table, reconstruct_path
from beam_core.bidirectional_search import bidirectional_expand
from core.utils import (
    FACELET_TO_FACE, FACE_NORMALS, BASE_POSITIONS,
)

# ---------------------------------------------------------------------------
# 路径
# ---------------------------------------------------------------------------
PKL_DIR = _ROOT / "Vedio_beam_search" / "output" / "test3"
TABLE_DIR = _ROOT / "Vedio_beam_search" / "output" / "test2"
LOG_DIR = _ROOT / "Vedio_beam_search" / "log"
SCRAMBLE_FILE = _ROOT.parent / "finaltest_scramble.md"

S0_FRAME_ID = 121   # 打乱状态所在帧号 (test3)

LOG_DIR.mkdir(parents=True, exist_ok=True)
_LOG_TIMESTAMP = time.strftime("%Y%m%d_%H%M%S")
logging.basicConfig(
    level=logging.DEBUG,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
    handlers=[
        logging.FileHandler(str(LOG_DIR / f"hierarchical_beam_{_LOG_TIMESTAMP}.log"), encoding="utf-8"),
        logging.StreamHandler(),
    ],
)
logger = logging.getLogger("hierarchical_beam")
logging.getLogger("bidirectional").setLevel(logging.INFO)

# ---------------------------------------------------------------------------
# 动作 & 置换表 (轻量: 不依赖 beam_core/bfs_search 的重导入链)
# ---------------------------------------------------------------------------
ALL_ACTIONS = ['U', "U'", 'D', "D'", 'R', "R'", 'L', "L'",
               'F', "F'", 'B', "B'", 'M', "M'", 'E', "E'", 'S', "S'", None]
SLICE_MOVE_RE = re.compile(r"^[EMSems]'?$")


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


def apply_perm(facelets: bytes, act_idx: int, perms) -> bytes:
    p = perms[act_idx]
    return bytes(facelets[p[i]] for i in range(54))


def expand_scramble(scramble_str: str):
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


# ---------------------------------------------------------------------------
# 工具函数
# ---------------------------------------------------------------------------

def get_s0():
    """从打乱公式生成 S0 全知颜色表示 (54 元素, 值 0-5).

    1. 对 identity 置换应用打乱序列 → S0 置换 (位置表示, 值 0-53)
    2. 置换 → 颜色: s0_color[i] = SOLVED_COLORS[s0_perm[i]]
    """
    with open(SCRAMBLE_FILE, 'r') as f:
        scramble = f.read().strip()
    logger.info(f"打乱公式: {scramble}")

    perms = build_action_perms()
    action_map = {str(a) if a is not None else 'None': i
                  for i, a in enumerate(ALL_ACTIONS)}

    expanded = expand_scramble(scramble)
    cur = bytes(range(54))
    for move in expanded:
        cur = apply_perm(cur, action_map[move], perms)

    s0_perm = np.array(list(cur), dtype=np.uint8)
    assert sorted(s0_perm) == list(range(54)), "S0 不是有效置换!"

    # 置换 → 颜色表示
    from engine.cube_state import CubeStateEngine
    SOLVED_COLORS = CubeStateEngine.solved().get_all_facelets()
    s0_colors = np.array([SOLVED_COLORS[p] for p in s0_perm], dtype=np.uint8)

    logger.info(f"S0 颜色表示: {list(s0_colors)}")
    logger.info(f"  UNKNOWN: {int((s0_colors == 7).sum())}, "
                f"colors used: {sorted(set(s0_colors))}")
    return s0_colors


def load_observation(frame_id: int):
    """加载 pkl 帧, 返回 (target_wca, visible_wca, rvec)."""
    pkl_path = PKL_DIR / f"f{frame_id}_data.pkl"
    with open(pkl_path, 'rb') as f:
        obs = pickle.load(f)
    colors = list(obs['colors_array'])
    rvec = obs.get('rvec')
    if rvec is not None:
        rvec = rvec.copy()
    else:
        rvec = None

    # Kabsch 对齐: geometry → WCA standard
    geo_to_std: Dict[str, str] = {}
    for center_idx, geo_face in GEO_FACE_OF_CENTER.items():
        oc = colors[center_idx]
        if oc == UNKNOWN:
            continue
        std_face = VIRT_COLOR_TO_FACE.get(oc)
        if std_face is not None:
            geo_to_std[geo_face] = std_face

    aligned = swap_d_rows(align_observed_to_standard(colors))
    target = np.array(aligned, dtype=np.uint8)

    if rvec is not None:
        rvec_ = rvec.reshape(3, 1).astype(np.float64)
        geo_visible = compute_visible_facelets(rvec_)
    else:
        geo_visible = [i for i, c in enumerate(colors) if c != UNKNOWN]

    if len(geo_to_std) < 2:
        visible = []
        for vi in geo_visible:
            geo_face = FACELET_TO_FACE[vi]
            local_i = vi - GEO_FACE_START[geo_face]
            std_face = geo_to_std.get(geo_face)
            if std_face is not None:
                visible.append(GEO_FACE_START[std_face] + local_i)
        if not visible:
            visible = [i for i, c in enumerate(target) if c != UNKNOWN]
    else:
        geo_n, std_n = [], []
        for geo_f, std_f in geo_to_std.items():
            geo_n.append(FACE_NORMALS[geo_f])
            std_n.append(FACE_NORMALS[std_f])
        A = np.array(geo_n).T
        B = np.array(std_n).T
        M = B @ A.T
        U, _, Vt = np.linalg.svd(M)
        R_kab = U @ Vt
        if np.linalg.det(R_kab) < 0:
            Vt[-1, :] *= -1
            R_kab = U @ Vt
        rotated = (R_kab @ BASE_POSITIONS.T).T
        visible = []
        for vi in geo_visible:
            pos_rotated = rotated[vi]
            dists = np.sum((BASE_POSITIONS - pos_rotated) ** 2, axis=1)
            visible.append(int(np.argmin(dists)))
        visible = sorted(set(visible))

    return target, visible


# ---------------------------------------------------------------------------
# 分层束搜索核心
# ---------------------------------------------------------------------------

# 候选类型: (colors_54, path, depth_from_s0)
Candidate = Tuple[np.ndarray, List[str], int]


def filter_by_depth(states: np.ndarray, depths: np.ndarray,
                    depth_limit: int) -> Tuple[np.ndarray, np.ndarray]:
    """过滤 C6 表: 仅保留深度 ≤ depth_limit 的状态.

    Returns:
        filtered_states: (M,) 置换索引
        depth_mask: (N,) bool, 原表 → 过滤映射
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
    """对每个候选独立投影, 保留所有无矛盾结果, 去重.

    "无矛盾": 候选可见面元中已知颜色全部匹配 (score == n_known).
    """
    merged: Dict[bytes, Candidate] = {}
    full_indices = np.where(depth_mask)[0]  # filtered idx → full table idx

    for prev_colors, prev_path, prev_depth in candidates:
        prev_colors = np.asarray(prev_colors, dtype=np.uint8)
        colors = prev_colors[filtered_states]           # (M, 54)
        vis_colors = colors[:, visible]
        vis_target = target[visible]
        matches = (vis_target != 7) & (vis_colors == vis_target)
        scores = matches.sum(axis=1).astype(np.int32)

        # 保留所有无矛盾候选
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

    # 按深度排序
    result = sorted(merged.values(), key=lambda x: x[2])
    return result


# ---------------------------------------------------------------------------
# 主流程
# ---------------------------------------------------------------------------

def main():
    # ── 1. 获取 S0 ──
    logger.info("获取 S0 (首帧全知状态)...")
    t0 = time.perf_counter()
    S0_colors = get_s0()
    logger.info(f"S0: {list(S0_colors)} ({time.perf_counter() - t0:.1f}s)")

    # ── 2. 加载 C6 表 ──
    logger.info("加载 C6 表...")
    t0 = time.perf_counter()
    states, parents, depths, index = load_table(TABLE_DIR)
    logger.info(f"C6: {states.shape[0]:,} states, depth=[{depths.min()}, {depths.max()}], "
                f"index={len(index):,} ({time.perf_counter() - t0:.1f}s)")

    # ── 2b. 加载 C3 表 (逆向, depth≤3) ──
    bwd_states = np.load(TABLE_DIR / "bfs_c3_states.npy")
    bwd_parents = np.load(TABLE_DIR / "bfs_c3_parents.npy")
    bwd_depths = np.load(TABLE_DIR / "bfs_c3_depth.npy")
    logger.info(f"C3: {bwd_states.shape[0]:,} states, depth=[{bwd_depths.min()}, {bwd_depths.max()}]")

    # 注意: S0 是 18 步打乱态, 必定不在 6 步 C6 表中, 这是正常的.
    # C6 表是置换 delta, 通过 prev_colors[filtered_states] 作用到 S0 上.
    S0_bytes = bytes(S0_colors)
    s0_idx = index.get(S0_bytes)
    if s0_idx is not None:
        logger.info(f"S0 恰好在 C6 表中: idx={s0_idx}, depth={depths[s0_idx]}")
    else:
        logger.info("S0 不在 C6 表中 (打乱深度 >6, 符合预期)")

    # ── 3. 加载帧列表 (仅保留 S0 之后的帧) ──
    frames_path = PKL_DIR / "frame_index.txt"
    if not frames_path.exists():
        logger.error(f"帧列表不存在: {frames_path}")
        return
    with open(frames_path, 'r') as f:
        all_frames = sorted(int(x) for x in f.read().strip().split(','))
    frames = [x for x in all_frames if S0_FRAME_ID < x <= 1010]
    logger.info(f"帧列表: {len(all_frames)} 总帧, {len(frames)} 帧 in (f{S0_FRAME_ID}, f1010]")

    # ── 4. 逐帧分层束搜索 ──
    candidates: List[Candidate] = [(S0_colors.copy(), [], 0)]
    last_frame_id = S0_FRAME_ID
    stats = []

    logger.info(f"{'='*70}")
    logger.info(f"开始分层束搜索: S0=f{last_frame_id}, {len(frames)-1} 个后续帧")
    logger.info(f"{'='*70}")

    for fi, frame_id in enumerate(frames, start=1):
        gap = frame_id - last_frame_id
        # 帧>800 后手速变快, 用更密集的步长估计
        if frame_id > 800:
            depth_limit = gap // 5 + 1
        else:
            depth_limit = gap // 10 + 1
        t_step = time.perf_counter()

        # 加载观测
        target, visible = load_observation(frame_id)
        n_vis = len(visible)
        n_known = int((target[visible] != 7).sum())

        if n_known == 0:
            logger.warning(f"f{frame_id:>4d}  #{fi}  gap={gap}  "
                           f"→ 无已知面元, 跳过")
            continue

        if depth_limit <= 6:
            # 纯前向 C6
            filtered_states, depth_mask = filter_by_depth(states, depths, depth_limit)
            new_candidates = expand_candidates(
                candidates, filtered_states, depth_mask, parents,
                target, visible, n_known)
            mode = f"depth≤{depth_limit}"
        else:
            # 双向: 从小到大尝试正向深度, 避免直接上 6M 状态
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
            mode = "→".join(tried_modes)
            bwd_time = time.perf_counter() - t_bwd
            if bwd_time > 10:
                logger.info(f"  双向搜索耗时: {bwd_time:.1f}s, tried={tried_modes}")
        step_time = time.perf_counter() - t_step

        if new_candidates:
            candidates = new_candidates
            last_frame_id = frame_id
            depths_range = sorted(set(d for _, _, d in candidates))
            shortest_path = ' '.join(a for a in candidates[0][1] if a != 'None')
            logger.info(f"f{frame_id:>4d}  ✓  gap={gap}  "
                        f"{mode}  cands={len(candidates)}  "
                        f"vis={n_vis}  known={n_known}  ({step_time:.2f}s)")
            logger.info(f"  {len(new_candidates)} expanded, "
                        f"depths={depths_range[:5]}  shortest={shortest_path}")
            stats.append({
                'frame': frame_id, 'gap': gap, 'depth_limit': depth_limit,
                'candidates': len(new_candidates), 'visible': n_vis,
                'known': n_known, 'time': step_time, 'hit': True,
            })
        else:
            cumulative_gap = frame_id - last_frame_id
            logger.warning(f"f{frame_id:>4d}  ✗  gap={gap}  "
                           f"{mode}  vis={n_vis}  known={n_known}  "
                           f"({step_time:.2f}s)  table hit=0  → 跳过")
            stats.append({
                'frame': frame_id, 'gap': gap, 'depth_limit': depth_limit,
                'candidates': 0, 'visible': n_vis,
                'known': n_known, 'time': step_time, 'hit': False,
            })
            if cumulative_gap > 80:
                logger.error(f"  → 搜索中断: 自 f{last_frame_id} 起累计 gap={cumulative_gap} > 50")
                logger.error(f"    最后命中: f{last_frame_id}, 首次未命中: f{frame_id}")
                break

    # ── 5. 汇总 ──
    logger.info(f"{'='*70}")
    logger.info(f"搜索完成. 最终候选数: {len(candidates)}, 最后帧: f{last_frame_id}")
    if candidates:
        logger.info(f"最终候选 (按深度排序, 前10):")
        for i, (colors, path, depth) in enumerate(candidates[:10]):
            eff = ' '.join(a for a in path if a != 'None')
            full = ' '.join(path)
            n_unknown = sum(1 for c in colors if c == 7)
            logger.info(f"  [{i}] depth={depth:>3d}  unknown={n_unknown}  [{eff}]")
            if len(path) > len([a for a in path if a != 'None']):
                logger.info(f"       full: {full}")

    # 汇总表
    if stats:
        logger.info(f"\n{'─'*60}")
        logger.info(f"{'frm':>5s} {'gap':>4s} {'dep':>3s} {'cand':>6s} "
                    f"{'vis':>4s} {'known':>5s} {'time':>6s}")
        for s in stats:
            tag = " ✗" if not s['hit'] else ""
            logger.info(f"f{s['frame']:>4d} {s['gap']:>4d} {s['depth_limit']:>3d} "
                        f"{s['candidates']:>6d} {s['visible']:>4d} "
                        f"{s['known']:>5d} {s['time']:>5.2f}s{tag}")

    n_hit = sum(1 for s in stats if s['hit'])
    logger.info(f"\n命中: {n_hit}/{len(stats)} 帧")

    # ── 6. 检查完全复原 ──
    from engine.cube_state import CubeStateEngine
    SOLVED = np.array(CubeStateEngine.solved().get_all_facelets(), dtype=np.uint8)
    solved_candidates = []
    for i, (colors, path, depth) in enumerate(candidates):
        if np.array_equal(np.asarray(colors, dtype=np.uint8), SOLVED):
            solved_candidates.append((i, colors, path, depth))

    logger.info(f"\n{'='*70}")
    if solved_candidates:
        logger.info(f"求解正确! 完全复原候选: {len(solved_candidates)}")
        for rank, (i, colors, path, depth) in enumerate(solved_candidates):
            eff = ' '.join(a for a in path if a != 'None')
            logger.info(f"  [{rank}] 原序号={i}  depth={depth}  [{eff}]")
    else:
        logger.info(f"未找到完全复原候选. 总计 {len(candidates)} 个候选.")
        # 列出最接近的候选
        best = max(range(len(candidates)), key=lambda j: int((np.asarray(candidates[j][0], dtype=np.uint8) == SOLVED).sum()))
        best_colors, best_path, best_depth = candidates[best]
        best_match = int((np.asarray(best_colors, dtype=np.uint8) == SOLVED).sum())
        logger.info(f"  最佳候选 [{best}]: {best_match}/54 match, depth={best_depth}")


if __name__ == "__main__":
    main()
