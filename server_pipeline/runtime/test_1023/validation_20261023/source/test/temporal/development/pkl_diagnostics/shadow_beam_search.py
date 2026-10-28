"""束搜索影子程序 — 模拟 run.py 中的搜索算法, 用于单帧对诊断。

用法:
    conda activate cube_visualization
    cd rubiks-cube-perception
    python test_Vedio/shadow_beam_search.py \
        --pkl-a output/run_20260626_3/f963_data.pkl \
        --pkl-b output/run_20260626_3/f968_data.pkl \
        --scramble "L2 U B2 D' R F' ..." \
        --max-steps 5
"""

import argparse
import pickle
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

_REPO = Path(__file__).resolve().parents[4]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

from core.temporal.beam_core.beam_search import (
    align_observed_to_standard,
    compute_visible_facelets,
    swap_d_rows,
    UNKNOWN,
    GEO_FACE_OF_CENTER,
    FACE_START as GEO_FACE_START,
    VIRT_COLOR_TO_FACE,
    FACE_NAMES,
)
from core.temporal.beam_core.solver import (
    scramble_to_s0,
    expand_candidates,
    filter_by_depth,
)
from core.temporal.beam_core.bidirectional_search import bidirectional_expand
from core.temporal.engine.cube_state import CubeStateEngine
from core.module_d_state.bitboard_synthesizer import _BODY_CENTER_EXPECTED, _CENTER_IDX_TO_FACE
from core.shared import FACELET_TO_FACE
from core.temporal.beam_core.table_store import load_table, reconstruct_path

COLOR_NAMES = {0: 'W', 1: 'Y', 2: 'G', 3: 'B', 4: 'R', 5: 'O', 7: '?'}
CENTER_LABELS = {4: 'U', 13: 'R', 22: 'F', 31: 'D', 40: 'L', 49: 'B'}


# ── 单 PKL 加载 (适配自 solver.load_observation) ──────────

def load_pkl(pkl_path: Path, *, ignore_ro: bool = False) -> Tuple[np.ndarray, List[int], dict]:
    """加载单个 PKL 文件, 返回 (aligned_target, visible_indices, info).

    aligned_target: 标准坐标下的 54 色 uint8
    visible_indices: 标准坐标下的可见面元索引列表
    info: 包含 geo_to_std, raw_colors, rvec 等的字典（用于诊断打印）
    """
    with open(pkl_path, 'rb') as f:
        obs = pickle.load(f)

    raw_colors = list(obs.get('colors_array', [UNKNOWN] * 54))
    aligned = swap_d_rows(align_observed_to_standard(raw_colors))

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

    info = {
        'raw': raw_colors,
        'aligned': list(aligned),
        'geo_to_std': geo_to_std,
        'rvec': rvec,
        'axis': obs.get('axis'),
        'theta1_deg': obs.get('theta1_deg'),
        'theta2_deg': obs.get('theta2_deg'),
        'frame_id': obs.get('frame_id'),
    }
    return target, visible, info


# ── 格式化 ──────────────────────────────────────────────

def fmt_colors(arr, per_row=18):
    """彩色数组 → 紧凑字符串, UNKNOWN 显示为 ."""
    lines = []
    for i in range(0, len(arr), per_row):
        chunk = arr[i:i + per_row]
        line = ' '.join(COLOR_NAMES.get(int(c), '?') for c in chunk)
        lines.append(f"  [{i:2d}] {line}")
    return '\n'.join(lines)


def fmt_colors_per_face(arr):
    """按面分组显示: U/R/F/D/L/B 各一行."""
    lines = []
    face_ranges = {'U': range(0, 9), 'R': range(9, 18), 'F': range(18, 27),
                   'D': range(27, 36), 'L': range(36, 45), 'B': range(45, 54)}
    for fname in FACE_NAMES:
        fr = face_ranges[fname]
        line = ' '.join(COLOR_NAMES.get(int(arr[i]), '?') for i in fr)
        lines.append(f"  {fname}  {line}")
    return '\n'.join(lines)


def _fmt_center_row(frame_label, raw_colors, aligned_colors):
    """单帧中心色打印行."""
    parts = [f"{frame_label:>10s}"]
    for ci in [4, 13, 22, 31, 40, 49]:
        c_raw = int(raw_colors[ci]) if raw_colors is not None else 7
        c_aln = int(aligned_colors[ci]) if aligned_colors is not None else 7
        if c_raw == c_aln:
            parts.append(f"{COLOR_NAMES.get(c_raw,'?'):>5s}")
        else:
            parts.append(f"{COLOR_NAMES.get(c_raw,'?')}>{COLOR_NAMES.get(c_aln,'?')}")
    return ' '.join(parts)


# ── 主函数 ──────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="束搜索影子程序 — 单帧对搜索诊断")
    parser.add_argument('--pkl-a', required=True, help='帧 A PKL 路径 (较早帧)')
    parser.add_argument('--pkl-b', required=True, help='帧 B PKL 路径 (较晚帧)')
    parser.add_argument('--scramble', required=True, help='WCA 打乱, 从复原态→状态A')
    parser.add_argument('--max-steps', type=int, required=True, help='A→B 最大步骤数')
    parser.add_argument('--table-dir', default=None, help='C6/C3 表目录 (默认 models/bfs_tables/)')
    parser.add_argument('--frame-id-a', type=int, default=None, help='帧 A 编号 (显示用)')
    parser.add_argument('--frame-id-b', type=int, default=None, help='帧 B 编号 (显示用)')
    parser.add_argument('--ignore-ro', action='store_true', help='Red(4)/Orange(5)→UNKNOWN')
    args = parser.parse_args()

    pkl_a = Path(args.pkl_a)
    pkl_b = Path(args.pkl_b)
    if not pkl_a.exists():
        print(f"ERROR: PKL-A 不存在: {pkl_a}")
        return 1
    if not pkl_b.exists():
        print(f"ERROR: PKL-B 不存在: {pkl_b}")
        return 1

    t0 = time.perf_counter()

    # ── S0: 打乱 → 状态A ──
    S0_colors = scramble_to_s0(args.scramble)

    # ── 加载 PKL ──
    target_a, visible_a, info_a = load_pkl(pkl_a, ignore_ro=args.ignore_ro)
    target_b, visible_b, info_b = load_pkl(pkl_b, ignore_ro=args.ignore_ro)

    fid_a = args.frame_id_a or info_a.get('frame_id', '?')
    fid_b = args.frame_id_b or info_b.get('frame_id', '?')

    # ── 打印 ──
    gap = (fid_b - fid_a) if isinstance(fid_a, int) and isinstance(fid_b, int) else '?'
    print(f"{'='*72}")
    print(f"Shadow Beam Search:  f{fid_a} → f{fid_b}   gap={gap}   max_steps={args.max_steps}")
    print(f"打乱: {args.scramble}")
    print(f"{'='*72}")

    # S0 colors (WCA standard layout)
    print(f"\n── S0 (打乱后, WCA 标准布局) ──")
    print(fmt_colors_per_face(S0_colors))

    # RAW body-frame
    print(f"\n── 帧 A (f{fid_a}) RAW body-frame ──")
    print(f"axis={info_a['axis']}  θ1={info_a.get('theta1_deg','?')}°  θ2={info_a.get('theta2_deg','?')}°")
    print(fmt_colors_per_face(info_a['raw']))

    print(f"\n── 帧 B (f{fid_b}) RAW body-frame ──")
    print(f"axis={info_b['axis']}  θ1={info_b.get('theta1_deg','?')}°  θ2={info_b.get('theta2_deg','?')}°")
    print(fmt_colors_per_face(info_b['raw']))

    # ALIGNED (standard) — 这是束搜索实际使用的
    print(f"\n── 帧 A ALIGNED (standard, 束搜索输入) ──")
    print(f"geo→std: {info_a['geo_to_std']}")
    print(f"visible: {len(visible_a)} facelets")
    print(fmt_colors_per_face(info_a['aligned']))

    print(f"\n── 帧 B ALIGNED (standard, 束搜索输入) ──")
    print(f"geo→std: {info_b['geo_to_std']}")
    print(f"visible: {len(visible_b)} facelets")
    print(fmt_colors_per_face(info_b['aligned']))

    # 中心色对比
    print(f"\n── 中心色对比 ──")
    print(f"         {'body[4]':>6s} {'body[13]':>6s} {'body[22]':>6s} {'body[31]':>6s} {'body[40]':>6s} {'body[49]':>6s}")
    print(f"expected  {COLOR_NAMES[0]:>6s} {COLOR_NAMES[4]:>6s} {COLOR_NAMES[2]:>6s} {COLOR_NAMES[1]:>6s} {COLOR_NAMES[5]:>6s} {COLOR_NAMES[3]:>6s}")
    print(_fmt_center_row(f"S0", S0_colors, S0_colors))
    print(_fmt_center_row("A raw", info_a['raw'], info_a['aligned']))
    print(_fmt_center_row("B raw", info_b['raw'], info_b['aligned']))

    # S0 vs A 一致性检查
    print(f"\n── S0 vs 帧 A 一致性 ──")
    s0_mismatch = 0
    for vi in visible_a:
        sc = S0_colors[vi]
        ac = target_a[vi]
        if sc != UNKNOWN and ac != UNKNOWN and sc != ac:
            s0_mismatch += 1
            print(f"  standard[{vi}] S0={COLOR_NAMES.get(sc,'?')} A={COLOR_NAMES.get(ac,'?')}  MISMATCH")
    if s0_mismatch == 0:
        print(f"  S0 与帧 A 可见面元一致 (visible={len(visible_a)})")

    # 已知面元数
    n_known_a = int((target_a[visible_a] != UNKNOWN).sum())
    n_known_b = int((target_b[visible_b] != UNKNOWN).sum())
    print(f"\n── 束搜索摘要 ──")
    print(f"帧 A  visible={len(visible_a)}  known={n_known_a}")
    print(f"帧 B  visible={len(visible_b)}  known={n_known_b}")

    if n_known_b == 0:
        print("帧 B 无已知面元, 跳过搜索")
        return 0

    # ── 加载表 ──
    table_dir = Path(args.table_dir) if args.table_dir else _REPO / 'models' / 'bfs_tables'
    print(f"\n加载 C6/C3 表: {table_dir}")
    states, parents, depths, index = load_table(table_dir)
    fwd_states_np = np.asarray(states, dtype=np.uint8)
    print(f"  C6: {states.shape[0]:,} states, depth=[{depths.min()}, {depths.max()}]")

    bwd_states = np.load(table_dir / "bfs_c3_states.npy")
    bwd_parents = np.load(table_dir / "bfs_c3_parents.npy")
    bwd_depths = np.load(table_dir / "bfs_c3_depth.npy")
    print(f"  C3: {bwd_states.shape[0]:,} states, depth=[{bwd_depths.min()}, {bwd_depths.max()}]")

    # ── 搜索 ──
    candidates: list = [(S0_colors.copy(), [], 0)]
    depth_limit = min(args.max_steps, 10)
    t_search = time.perf_counter()

    if depth_limit <= 6:
        mode = f"C6 depth≤{depth_limit}"
        filtered_states, depth_mask = filter_by_depth(states, depths, depth_limit)
        new_candidates = expand_candidates(
            candidates, filtered_states, depth_mask, parents,
            target_b, visible_b, n_known_b)
    else:
        mode = f"bidirectional C6+C3 (max={depth_limit})"
        new_candidates = None
        for fwd_d in range(min(6, depth_limit - 1), 7):
            bwd_d = min(3, depth_limit - fwd_d)
            if bwd_d <= 0:
                continue
            new_candidates = bidirectional_expand(
                candidates, target_b,
                fwd_states_np, parents, depths, fwd_d,
                bwd_states, bwd_parents, bwd_depths, bwd_d)
            if new_candidates:
                mode += f" [fwd≤{fwd_d}+bwd≤{bwd_d}]"
                break

    search_time = time.perf_counter() - t_search

    print(f"\n── 搜索结果: {mode} ({search_time:.2f}s) ──")
    if new_candidates:
        print(f"✓ 找到 {len(new_candidates)} 个候选:")
        for i, (colors, path, depth) in enumerate(new_candidates):
            eff = ' '.join(a for a in path if a != 'None')
            print(f"  [{i+1}] depth={depth}  path: {eff if eff else '(empty)'}")
            # 打印候选状态颜色 (按面)
            print(fmt_colors_per_face(colors))
            print()
    else:
        print("✗ 无匹配候选")
        # 诊断: 打印 target 中哪些面元被期望但 S0 无法匹配
        print(f"\n  target (visible={len(visible_b)}, known={n_known_b}):")
        print(f"  期望颜色 (visible only):")
        for vi in visible_b:
            tc = target_b[vi]
            if tc != UNKNOWN:
                face_name = None
                for fn, fr in zip(FACE_NAMES, [range(0,9), range(9,18), range(18,27),
                                                range(27,36), range(36,45), range(45,54)]):
                    if vi in fr:
                        face_name = fn
                        break
                print(f"    std[{vi:2d}] ({face_name}) = {COLOR_NAMES.get(int(tc),'?')}")

    # ── 耗时 ──
    print(f"\n── 总耗时: {time.perf_counter() - t0:.2f}s ──")
    return 0


if __name__ == '__main__':
    sys.exit(main())
