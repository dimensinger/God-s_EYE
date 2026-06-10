"""双向搜索性能基准测试.

对比新旧 bidirectional_expand 的性能和结果一致性.
用法:
    /opt/anaconda3/envs/cube_visualization/bin/python3 \
        Vedio_beam_search/test/test_bidirectional_perf.py
"""

import sys
import time
import pickle
import logging
from pathlib import Path
from typing import Dict, List, Tuple
import numpy as np

_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_ROOT))
sys.path.insert(0, str(_ROOT / "Vedio_beam_search"))

from engine.move_tables import MOVES
from beam_core.bidirectional_search import (
    bidirectional_expand,
    _precompute_bwd_info,
    _process_candidate,
    _invert_path,
    reconstruct_path,
    _count_effective,
    ALL_ACTIONS,
    ACTION_IDX,
    INVERSE_CODE,
    _get_action_perms,
)

# ── 配置 ──
TABLE_DIR = _ROOT / "Vedio_beam_search" / "output" / "test2"
PKL_DIR = _ROOT / "Vedio_beam_search" / "output" / "test3"
FRAME_ID = 958  # 之前耗时 585s 的帧

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("perf_test")

Candidate = Tuple[np.ndarray, List[str], int]

# ── 旧版实现 (复刻, 用于对比) ──

def bidirectional_expand_v1(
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
    """旧版: 每候选建完整 (M,54) 矩阵 + 逐 bwd 渐进过滤."""
    c6_mask = c6_depths <= c6_depth_limit
    c6_f_states = c6_states[c6_mask]
    c6_f_idx = np.where(c6_mask)[0]

    bwd_mask = bwd_depths <= bwd_depth_limit
    bwd_f_states = bwd_states[bwd_mask]
    bwd_f_idx = np.where(bwd_mask)[0]

    merged: Dict[bytes, Candidate] = {}

    for ci, (prev_colors, prev_path, prev_depth) in enumerate(candidates):
        prev_colors = np.asarray(prev_colors, dtype=np.uint8)

        # 旧版: 建完整 (M, 54) 矩阵
        t0 = time.perf_counter()
        fwd_colors = prev_colors[c6_f_states]
        t_fwd = time.perf_counter() - t0

        t_filter = 0.0
        t_collision = 0.0

        for bwd_local, bwd_all_idx in enumerate(bwd_f_idx):
            bwd_perm = bwd_f_states[bwd_local]
            bwd_partial = target[bwd_perm]
            mask = bwd_partial != 7
            n_known_bwd = int(mask.sum())
            if n_known_bwd == 0:
                continue

            mask_pos = np.where(mask)[0]

            t1 = time.perf_counter()
            if n_known_bwd <= 2:
                matches = np.all(fwd_colors[:, mask] == bwd_partial[mask], axis=1)
                hit_local = np.where(matches)[0]
            else:
                survivors = fwd_colors[:, mask_pos[0]] == bwd_partial[mask_pos[0]]
                survivors &= (fwd_colors[:, mask_pos[1]] == bwd_partial[mask_pos[1]])
                surv_idx = np.where(survivors)[0]
                if len(surv_idx) == 0:
                    t_filter += time.perf_counter() - t1
                    continue
                subset = fwd_colors[surv_idx]
                sub_matches = np.all(subset[:, mask] == bwd_partial[mask], axis=1)
                hit_local = surv_idx[np.where(sub_matches)[0]]
            t_filter += time.perf_counter() - t1

            if len(hit_local) == 0:
                continue

            t2 = time.perf_counter()
            bwd_path_raw = reconstruct_path(int(bwd_all_idx), bwd_parents)
            bwd_inverted = _invert_path(bwd_path_raw)
            bwd_dist = _count_effective(bwd_path_raw)

            for lidx in hit_local:
                fwd_all_idx = c6_f_idx[lidx]
                fwd_path = reconstruct_path(int(fwd_all_idx), c6_parents)
                fwd_dist = _count_effective(fwd_path)

                full_path = prev_path + fwd_path + bwd_inverted
                full_depth = prev_depth + fwd_dist + bwd_dist

                full_colors = fwd_colors[lidx].copy()
                action_perms = _get_action_perms()
                for move_name in bwd_inverted:
                    if move_name != 'None':
                        p = action_perms[ACTION_IDX[move_name]]
                        full_colors = np.array([full_colors[pi] for pi in p], dtype=np.uint8)

                key = bytes(full_colors)
                if key not in merged or full_depth < merged[key][2]:
                    merged[key] = (full_colors, full_path, full_depth)
            t_collision += time.perf_counter() - t2

        n_fwd = len(c6_f_idx)
        logger.info(f"  v1 cand[{ci}]: fwd_proj={t_fwd:.3f}s ({(n_fwd*54/1e6):.0f}MB), "
                    f"filter={t_filter:.3f}s, collision={t_collision:.3f}s")

    return sorted(merged.values(), key=lambda x: x[2])


def make_synthetic_candidates(n: int, seed: int = 42) -> List[Candidate]:
    """构造 n 个合成候选, 从 S0 出发随机走 5-20 步."""
    from engine.cube_state import CubeStateEngine
    SOLVED = np.array(CubeStateEngine.solved().get_all_facelets(), dtype=np.uint8)

    rng = np.random.RandomState(seed)
    perms = _get_action_perms()
    face_actions = list(range(12))  # U/U'/D/D'/... 不含 slice/None

    candidates = []
    for i in range(n):
        n_steps = rng.randint(5, 21)
        colors = SOLVED.copy()
        path = []
        for _ in range(n_steps):
            act = int(rng.choice(face_actions))
            p = perms[act]
            colors = np.array([colors[pi] for pi in p], dtype=np.uint8)
            path.append(str(ALL_ACTIONS[act]))
        depth_from_s0 = n_steps  # 近似
        candidates.append((colors, path, depth_from_s0))

    return candidates


def main():
    # ── 加载表 ──
    logger.info("加载 C6/C3 表...")
    t0 = time.perf_counter()
    c6_states = np.load(TABLE_DIR / "bfs_states.npy")
    c6_parents = np.load(TABLE_DIR / "bfs_parents.npy")
    c6_depths = np.load(TABLE_DIR / "bfs_depth.npy")

    bwd_states = np.load(TABLE_DIR / "bfs_c3_states.npy")
    bwd_parents = np.load(TABLE_DIR / "bfs_c3_parents.npy")
    bwd_depths = np.load(TABLE_DIR / "bfs_c3_depth.npy")
    logger.info(f"  加载完成 ({time.perf_counter() - t0:.1f}s)")
    logger.info(f"  C6: {c6_states.shape[0]:,} states, "
                f"C3: {bwd_states.shape[0]:,} states")

    # ── 加载 f958 观测 ──
    pkl_path = PKL_DIR / f"f{FRAME_ID}_data.pkl"
    with open(pkl_path, 'rb') as f:
        obs = pickle.load(f)

    from beam_core.beam_search import (
        align_observed_to_standard, swap_d_rows, UNKNOWN,
        GEO_FACE_OF_CENTER, VIRT_COLOR_TO_FACE,
    )
    from core.utils import FACELET_TO_FACE, FACE_NORMALS, BASE_POSITIONS

    colors = list(obs['colors_array'])
    rvec = obs.get('rvec')
    if rvec is not None:
        rvec = rvec.copy()

    geo_to_std = {}
    for center_idx, geo_face in GEO_FACE_OF_CENTER.items():
        oc = colors[center_idx]
        if oc == UNKNOWN:
            continue
        std_face = VIRT_COLOR_TO_FACE.get(oc)
        if std_face is not None:
            geo_to_std[geo_face] = std_face

    aligned = swap_d_rows(align_observed_to_standard(colors))
    target = np.array(aligned, dtype=np.uint8)
    n_known = int((target != 7).sum())
    logger.info(f"f{FRAME_ID}: {n_known}/54 known facelets")

    # ── 构造合成候选 ──
    candidates = make_synthetic_candidates(32, seed=42)
    logger.info(f"构造 {len(candidates)} 个合成候选 "
                f"(depth range: {min(c[2] for c in candidates)}-{max(c[2] for c in candidates)})")

    # ── 测试配置 ──
    configs = [
        # (c6_depth, bwd_depth, label)
        (3, 3, "fwd≤3+bwd≤3  (~3K fwd)"),
        (4, 3, "fwd≤4+bwd≤3  (~38K fwd)"),
        (5, 3, "fwd≤5+bwd≤3  (~475K fwd)"),
        (6, 3, "fwd≤6+bwd≤3  (~5.9M fwd) — 旧版默认"),
    ]

    # ── 缩放测试: 候选数 vs 耗时 ──
    candidate_counts = [1, 2, 4, 8, 16, 32]

    print("\n" + "=" * 80)
    print("新版 (v2) 缩放测试")
    print("=" * 80)

    for fwd_d, bwd_d, label in configs:
        print(f"\n--- {label} ---")
        print(f"{'n_cands':>8s}  {'time':>8s}  {'hits':>6s}  {'unique':>6s}  "
              f"{'ms/cand':>8s}")

        for n_cands in candidate_counts:
            subset = candidates[:n_cands]

            t0 = time.perf_counter()
            result = bidirectional_expand(
                subset, target,
                c6_states, c6_parents, c6_depths, fwd_d,
                bwd_states, bwd_parents, bwd_depths, bwd_d,
            )
            elapsed = time.perf_counter() - t0

            n_unique = len(result)
            # 统计碰撞数 (= 总命中, 每个候选的命中之和)
            total_hits = 0
            for ci, (pc, pp, pd) in enumerate(subset):
                pc = np.asarray(pc, dtype=np.uint8)
                cand_m = _process_candidate(
                    pc, pp, pd,
                    c6_states[c6_depths <= fwd_d],
                    np.where(c6_depths <= fwd_d)[0],
                    c6_parents,
                    _precompute_bwd_info(
                        bwd_states[bwd_depths <= bwd_d],
                        np.where(bwd_depths <= bwd_d)[0],
                        target, bwd_parents),
                )
                total_hits += len(cand_m)

            ms_per = elapsed / n_cands * 1000 if n_cands > 0 else 0
            print(f"{n_cands:>8d}  {elapsed:>7.3f}s  {total_hits:>6d}  "
                  f"{n_unique:>6d}  {ms_per:>7.0f}ms")

            if elapsed > 30:
                print(f"  ⚠ 超过 30s, 跳过更大的 n_cands")
                break

    # ── 与旧版对比 (仅在 fwd≤6+bwd≤3, 1 候选) ──
    print("\n" + "=" * 80)
    print("新旧对比: fwd≤6+bwd≤3, 1 候选")
    print("=" * 80)

    subset = candidates[:1]

    # 预热
    _ = bidirectional_expand(
        subset, target,
        c6_states, c6_parents, c6_depths, 4,
        bwd_states, bwd_parents, bwd_depths, 3,
    )

    # 新版
    t0 = time.perf_counter()
    result_v2 = bidirectional_expand(
        subset, target,
        c6_states, c6_parents, c6_depths, 6,
        bwd_states, bwd_parents, bwd_depths, 3,
    )
    t_v2 = time.perf_counter() - t0

    # 旧版
    t0 = time.perf_counter()
    result_v1 = bidirectional_expand_v1(
        subset, target,
        c6_states, c6_parents, c6_depths, 6,
        bwd_states, bwd_parents, bwd_depths, 3,
    )
    t_v1 = time.perf_counter() - t0

    print(f"  旧版: {t_v1:.3f}s, {len(result_v1)} unique")
    print(f"  新版: {t_v2:.3f}s, {len(result_v2)} unique")
    print(f"  加速比: {t_v1/t_v2:.1f}x" if t_v2 > 0 else "  N/A")

    # 结果一致性
    v1_keys = {bytes(c[0]) for c in result_v1}
    v2_keys = {bytes(c[0]) for c in result_v2}
    if v1_keys == v2_keys:
        print("  结果一致 ✓")
    else:
        print(f"  结果差异: v1 only={len(v1_keys - v2_keys)}, "
              f"v2 only={len(v2_keys - v1_keys)}")

    # ── 模拟实际场景: 渐进深度 ──
    print("\n" + "=" * 80)
    print("模拟渐进深度 (depth_limit=8, 1→32 候选)")
    print("=" * 80)

    for n_cands in candidate_counts:
        subset = candidates[:n_cands]
        tried = []
        result = None

        t0 = time.perf_counter()
        for fwd_d in range(4, 7):  # fwd≤4, fwd≤5, fwd≤6
            bwd_d = min(3, 8 - fwd_d)
            if bwd_d <= 0:
                continue
            result = bidirectional_expand(
                subset, target,
                c6_states, c6_parents, c6_depths, fwd_d,
                bwd_states, bwd_parents, bwd_depths, bwd_d,
            )
            tried.append(f"fwd≤{fwd_d}+bwd≤{bwd_d}")
            if result:
                break
        elapsed = time.perf_counter() - t0

        n_hits = len(result) if result else 0
        print(f"  n={n_cands:>2d}: {elapsed:>6.3f}s  "
              f"tried={'→'.join(tried):>30s}  hits={n_hits}")


if __name__ == "__main__":
    main()
