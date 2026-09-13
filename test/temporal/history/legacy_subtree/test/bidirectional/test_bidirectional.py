"""双向树搜索性能测试.

模拟场景:
  1. 从还原态随机打乱 → S1
  2. 随机 N 步 (7≤N≤11) → S2
  3. 随机保留 9-15 个面元, 其余设 UNKNOWN
  4. 双向搜索 (正向 C6 + 逆向 Cn)
  5. 验证: 候选路径能否正确到达 S2

用法:
    python Vedio_beam_search/test/bidirectional/test_bidirectional.py
"""

import sys, time, re, pickle, logging
from pathlib import Path
from typing import Dict, List, Tuple, Optional
import numpy as np

_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_ROOT))
sys.path.insert(0, str(_ROOT / "Vedio_beam_search"))

from engine.move_tables import MOVES
from engine.cube_state import CubeStateEngine
from beam_core.bidirectional_search import (
    bidirectional_expand, Candidate, reconstruct_path,
    ALL_ACTIONS, ACTION_IDX, INVERSE_CODE,
)
from beam_core.beam_search import UNKNOWN

COLOR_NAMES = {0: 'W', 1: 'Y', 2: 'G', 3: 'B', 4: 'R', 5: 'O', 7: '·'}

# ── 常量 ──
TABLE_DIR = _ROOT / "output" / "test2"
C6_STATES = np.load(TABLE_DIR / "bfs_states.npy")
C6_PARENTS = np.load(TABLE_DIR / "bfs_parents.npy")
C6_DEPTHS = np.load(TABLE_DIR / "bfs_depth.npy")
with open(TABLE_DIR / "bfs_index.pkl", "rb") as f:
    C6_INDEX = pickle.load(f)

SOLVED_COLORS = CubeStateEngine.solved().get_all_facelets()

SLICE_MOVE_RE = re.compile(r"^[EMSems]'?$")


# ── 动作置换 (从现有代码复用) ──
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


def apply_perm(colors: np.ndarray, act_idx: int, perms: List[Tuple[int, ...]]) -> np.ndarray:
    p = perms[act_idx]
    return np.array([colors[pi] for pi in p], dtype=np.uint8)


def random_scramble(rng: np.random.Generator, min_len: int = 10, max_len: int = 25):
    """随机打乱序列 (面转动 + 中层转动)."""
    n = int(rng.integers(min_len, max_len + 1))
    moves = []
    last = -1
    for _ in range(n):
        while True:
            a = int(rng.integers(0, 18))  # 0-17 face/slice, 18=None excluded
            if a == last:
                continue
            inv = INVERSE_CODE.get(a)
            if inv is not None and inv == last:
                continue
            break
        moves.append(a)
        last = a
    return moves


def random_N_step(rng: np.random.Generator, N: int):
    """随机 N 步 (避免逆操作)."""
    moves = []
    last = -1
    for _ in range(N):
        while True:
            a = int(rng.integers(0, 18))
            if a == last:
                continue
            inv = INVERSE_CODE.get(a)
            if inv is not None and inv == last:
                continue
            break
        moves.append(a)
        last = a
    return moves


def load_bwd_table():
    """加载 C3 逆向表 (包含 depth 0-3, 可过滤使用)."""
    for fn in ["bfs_c3_states.npy", "bfs_c3_parents.npy", "bfs_c3_depth.npy"]:
        if not (TABLE_DIR / fn).exists():
            raise FileNotFoundError(f"C3 表未构建: {TABLE_DIR / fn}")
    states = np.load(TABLE_DIR / "bfs_c3_states.npy")
    parents = np.load(TABLE_DIR / "bfs_c3_parents.npy")
    depths = np.load(TABLE_DIR / "bfs_c3_depth.npy")
    return states, parents, depths


def run_single_test(N: int, known_range: Tuple[int, int], n_trials: int = 20):
    """对指定 N 运行多次测试.

    Args:
        N: S1→S2 的有效步数
        known_range: (min_known, max_known) 保留面元数范围
        n_trials: 试验次数
    """
    perms = build_action_perms()
    rng = np.random.default_rng(42)

    # 确定逆向深度 (总深度 = 正向6 + 逆向(N-6))
    bwd_depth_limit = N - 6
    if bwd_depth_limit < 1:
        raise ValueError(f"N={N} ≤6, 不需要双向搜索")
    if bwd_depth_limit > 3:
        # C3 表最多到深度 3, 需要更大表时先报错
        raise ValueError(f"N={N} 逆向深度={bwd_depth_limit} >3, 需构建 C{bwd_depth_limit} 表")

    bwd_states, bwd_parents, bwd_depths = load_bwd_table()

    hits = 0
    total_cands = 0
    total_time = 0.0
    fail_examples = []

    for trial in range(n_trials):
        # 1. 打乱 → S1
        sc = random_scramble(rng, 15, 20)
        s1_colors = SOLVED_COLORS.copy()
        for a in sc:
            s1_colors = apply_perm(s1_colors, a, perms)

        # 2. N 步 → S2
        n_moves = random_N_step(rng, N)
        s2_colors = s1_colors.copy()
        for a in n_moves:
            s2_colors = apply_perm(s2_colors, a, perms)

        # 3. Mask S2: 随机保留 9-15 个面元
        n_keep = int(rng.integers(known_range[0], known_range[1] + 1))
        keep_idx = rng.choice(54, n_keep, replace=False)
        target = np.full(54, UNKNOWN, dtype=np.uint8)
        for i in keep_idx:
            target[i] = s2_colors[i]

        visible = sorted(keep_idx)
        n_known = int((target[visible] != UNKNOWN).sum())

        # 4. 双向搜索
        # S1 作为唯一候选 (全知, 无路径, depth=0)
        # 但从 S1 出发用 C6 表时, 需要对 S1 应用 C6 置换得到候选的 forward 状态
        # 关键: 我们以 S1 的 colors 为初始状态, 在 expand 时 prev_colors[c6_states] 得到从 S1 出发的 C6 可达状态
        candidates: List[Candidate] = [(s1_colors.copy(), [], 0)]

        t0 = time.perf_counter()
        new_cands = bidirectional_expand(
            candidates, target,
            C6_STATES, C6_PARENTS, C6_DEPTHS, 6,
            bwd_states, bwd_parents, bwd_depths, bwd_depth_limit,
        )
        elapsed = time.perf_counter() - t0
        total_time += elapsed
        total_cands += len(new_cands)

        # 5. 验证: 候选路径是否与观测一致 (已知面元全部匹配)?
        found_consistent = False
        found_exact = False
        for colors, path, depth in new_cands:
            test = s1_colors.copy()
            for move_name in path:
                if move_name == 'None':
                    continue
                test = apply_perm(test, ACTION_IDX[move_name], perms)
            # 严格: 全量匹配 (仅当所有面元都观测到时才可能)
            if np.array_equal(test, s2_colors):
                found_exact = True
            # 宽松: 已知面元一致 (算法实际能验证的)
            if np.all(test[keep_idx] == s2_colors[keep_idx]):
                found_consistent = True

        if found_consistent:
            hits += 1
        else:
            fail_examples.append({
                'trial': trial,
                'scramble': ' '.join(ALL_ACTIONS[a] for a in sc),
                'N': N,
                'moves': ' '.join(ALL_ACTIONS[a] for a in n_moves),
                'n_keep': n_keep,
                'n_cands': len(new_cands),
                'time': elapsed,
                'found_exact': found_exact,
            })

        if (trial + 1) % 5 == 0:
            print(f"  N={N}: {trial+1}/{n_trials}  hit={hits}/{trial+1}", flush=True)

    print(f"\n  N={N} 结果: {hits}/{n_trials} 命中, 平均候选={total_cands/n_trials:.0f}, "
          f"平均耗时={total_time/n_trials:.3f}s", flush=True)
    if fail_examples:
        for fe in fail_examples[:3]:
            extra = " (exact found)" if fe.get('found_exact') else ""
            print(f"    未命中: trial={fe['trial']} N={fe['N']} moves={fe['moves']} "
                  f"n_keep={fe['n_keep']} cands={fe['n_cands']}{extra}", flush=True)

    return hits, n_trials, total_cands / n_trials, total_time / n_trials


def debug_single(N: int, seed: int = 42):
    """单次详细调试: 打印每一步的内部状态."""
    logging.basicConfig(level=logging.DEBUG, format="  %(levelname)s [%(name)s] %(message)s")
    logger = logging.getLogger("bidirectional")
    logger.setLevel(logging.DEBUG)

    perms = build_action_perms()
    rng = np.random.default_rng(seed)

    bwd_depth_limit = N - 6
    bwd_states, bwd_parents, bwd_depths = load_bwd_table()

    print(f"\n{'='*60}")
    print(f"单次调试: N={N} (正向6 + 逆向{bwd_depth_limit}), seed={seed}")
    print(f"{'='*60}")

    # 1. 打乱 → S1
    sc = random_scramble(rng, 15, 20)
    s1_colors = SOLVED_COLORS.copy()
    for a in sc:
        s1_colors = apply_perm(s1_colors, a, perms)
    print(f"S1 打乱 ({len(sc)}步): {' '.join(ALL_ACTIONS[a] for a in sc)}")

    # 2. N 步 → S2
    n_moves = random_N_step(rng, N)
    s2_colors = s1_colors.copy()
    for a in n_moves:
        s2_colors = apply_perm(s2_colors, a, perms)
    ground_truth = ' '.join(ALL_ACTIONS[a] for a in n_moves)
    print(f"S2 真实路径 ({N}步): {ground_truth}")

    # 3. Mask: 保留 12 个面元
    n_keep = 12
    keep_idx = sorted(rng.choice(54, n_keep, replace=False))
    target = np.full(54, UNKNOWN, dtype=np.uint8)
    for i in keep_idx:
        target[i] = s2_colors[i]

    print(f"S2 掩码: {n_keep} 已知面元, 索引={keep_idx}")
    print(f"  已知值: {' '.join(COLOR_NAMES[target[i]] for i in keep_idx)}")

    # 4. 双向搜索
    candidates: List[Candidate] = [(s1_colors.copy(), [], 0)]
    print(f"\n开始双向搜索...")
    print(f"  C6 过滤后: {(C6_DEPTHS <= 6).sum():,} states, "
          f"C3 过滤后: {(bwd_depths <= bwd_depth_limit).sum()} states")

    t0 = time.perf_counter()
    new_cands = bidirectional_expand(
        candidates, target,
        C6_STATES, C6_PARENTS, C6_DEPTHS, 6,
        bwd_states, bwd_parents, bwd_depths, bwd_depth_limit,
    )
    elapsed = time.perf_counter() - t0
    print(f"\n耗时: {elapsed:.3f}s, 候选数: {len(new_cands)}")

    # 5. 验证
    print(f"\n验证 (前10候选):")
    found = False
    for i, (colors, path, depth) in enumerate(new_cands[:10]):
        eff = ' '.join(a for a in path if a != 'None')
        # 应用路径到 S1 验证
        test = s1_colors.copy()
        for move_name in path:
            if move_name == 'None':
                continue
            test = apply_perm(test, ACTION_IDX[move_name], perms)
        # 检查已知面元是否全匹配
        matches = np.sum(test[keep_idx] == s2_colors[keep_idx])
        full_match = np.array_equal(test, s2_colors)
        # 额外: path 应用到 S1 的结果应等于候选的 colors
        path_match = np.array_equal(test, colors)
        tag = " ✓ 完全正确!" if full_match else f" (匹配={matches}/{n_keep}"
        if not path_match:
            tag += " BUG:路径≠状态"
        tag += ")" if not full_match else ""
        if full_match:
            found = True
        print(f"  [{i}] depth={depth} eff_steps={len(path)-path.count('None')} "
              f"pathlen={len(path)} path={eff[:80]}{tag}")

    if not found:
        print(f"\n  未找到正确路径! 真实路径: {ground_truth}")
        for i, (colors, path, depth) in enumerate(new_cands[:3]):
            eff = ' '.join(a for a in path if a != 'None')
            print(f"  候选[{i}]: {eff}")

    return found


def _get_flag_int(flag: str, default: int) -> int:
    try:
        return int(sys.argv[sys.argv.index(flag) + 1])
    except (ValueError, IndexError):
        return default


def main():
    verbose = "--verbose" in sys.argv or "-v" in sys.argv
    single = "--single" in sys.argv or "-s" in sys.argv
    max_n = _get_flag_int("--max-n", 9)
    n_trials = _get_flag_int("--trials", 5 if verbose else 20)

    if single:
        N = _get_flag_int("--single", 7)
        N = _get_flag_int("-s", N)
        seed = _get_flag_int("--seed", 42)
        debug_single(N, seed)
        return

    if verbose:
        logging.basicConfig(level=logging.DEBUG, format="  %(levelname)s [%(name)s] %(message)s")

    def log(msg):
        print(msg, flush=True)

    log("=" * 60)
    log("双向树搜索性能测试")
    log("=" * 60)
    log(f"C6 表: {C6_STATES.shape[0]:,} states")
    log(f"C3 表: {load_bwd_table()[0].shape[0]:,} states")
    log("")

    all_results = []

    for N in [7, 8, 9]:
        if N > max_n:
            continue
        bwd_depth_limit = N - 6
        if bwd_depth_limit > 3:
            log(f"\nN={N}: 逆向深度={bwd_depth_limit} >3, 跳过 (需 C{bwd_depth_limit} 表)")
            continue
        log(f"\n{'─'*60}")
        log(f"N={N} (正向6 + 逆向{bwd_depth_limit}), 9-15 已知面元, {n_trials} 次试验")
        log(f"{'─'*60}")

        h, t, c, tm = run_single_test(N, (9, 15), n_trials)
        all_results.append((N, h, t, c, tm))

    # 汇总
    log(f"\n{'='*60}")
    log("汇总")
    log(f"{'='*60}")
    log(f"{'N':>4s} {'命中':>6s} {'命中率':>7s} {'平均候选':>8s} {'平均耗时':>9s}")
    for N, h, t, c, tm in all_results:
        log(f"{N:>4d} {h:>4d}/{t:<3d} {h/t*100:>6.1f}% {c:>7.0f} {tm:>8.3f}s")


if __name__ == "__main__":
    main()
