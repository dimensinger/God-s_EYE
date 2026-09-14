"""模拟两种采样策略的算力消耗 (基于 ground truth 有效帧).

策略 A (当前): coarse stride=20 → gap>50 逐帧填充
策略 B (甜心): 30帧甜心的双向边界自适应滑窗, 每 batch 8 帧:
    core (2x): +30
    left (3x): +12,+18,+24   (保底区)
    right (3x): +36,+42,+48  (贪婪区)
→ 然后对剩余 gap>50 做逐帧填充

均从 S0=121 (打乱帧) 开始向前推进.
"""

import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_ROOT))

PKL_DIR = _ROOT / "output" / "test3"
index_path = PKL_DIR / "frame_index.txt"
with open(index_path) as f:
    VALID_FRAMES = sorted(int(x) for x in f.read().strip().split(',') if x)
VALID_SET = set(VALID_FRAMES)
TOTAL_FRAMES = max(VALID_FRAMES) + 1
S0 = 121

BATCH_SIZE = 8
MAX_GAP = 50
COARSE_STRIDE = 20
SWEET_OFFSETS = [12, 18, 24, 30, 30, 36, 42, 48]


# ═══════════════════════════════════════════════════════════
# 间隙填充: 对锚点间距 > MAX_GAP 的区间逐帧补测
# ═══════════════════════════════════════════════════════════
def fill_gaps(anchors, max_frame, start=S0):
    """返回 (额外批次数, 额外帧数, 填充后的全部锚点). 只考虑 >=start 的区域."""
    gaps = []
    sorted_a = sorted(set(anchors))
    if not sorted_a:
        return 0, 0, []
    if sorted_a[0] - start > MAX_GAP:
        gaps.append((start, sorted_a[0]))
    for a, b in zip(sorted_a, sorted_a[1:]):
        if b - a > MAX_GAP:
            gaps.append((a, b))
    if max_frame - 1 - sorted_a[-1] > MAX_GAP:
        gaps.append((sorted_a[-1], max_frame - 1))

    gap_fids = []
    for left, right in gaps:
        gap_fids.extend(range(left + 1, right))

    n_batches = (len(gap_fids) + BATCH_SIZE - 1) // BATCH_SIZE if gap_fids else 0
    new_anchors = sorted_a + [f for f in gap_fids if f in VALID_SET]
    return n_batches, len(gap_fids), sorted(set(new_anchors))


# ═══════════════════════════════════════════════════════════
# 策略 A
# ═══════════════════════════════════════════════════════════
def strategy_a():
    # Phase 1: coarse (只取 >S0 的帧)
    coarse_fids = [f for f in range(S0, TOTAL_FRAMES, COARSE_STRIDE)]
    c_batches = (len(coarse_fids) + BATCH_SIZE - 1) // BATCH_SIZE
    c_frames = len(coarse_fids)
    anchors = [f for f in coarse_fids if f in VALID_SET]

    # Phase 2: fill gaps
    g_batches, g_frames, final_anchors = fill_gaps(anchors, TOTAL_FRAMES)

    return {
        'name': 'A (coarse + gap)',
        'phase1_batches': c_batches, 'phase1_frames': c_frames,
        'gap_batches': g_batches, 'gap_frames': g_frames,
        'total_batches': c_batches + g_batches,
        'total_frames': c_frames + g_frames,
        'anchors': len(final_anchors),
        'max_gap': max((b - a for a, b in zip(final_anchors, final_anchors[1:])), default=0),
    }


# ═══════════════════════════════════════════════════════════
# 策略 B
# ═══════════════════════════════════════════════════════════
def strategy_b():
    batches = 0
    frames_processed = set()
    anchors = []

    anchor = S0
    max_frame = TOTAL_FRAMES - 1

    while anchor < max_frame:
        batch_fids = [anchor + d for d in SWEET_OFFSETS if anchor + d <= max_frame]
        batch_fids = sorted(set(batch_fids))
        if not batch_fids:
            break

        batches += 1
        frames_processed.update(batch_fids)

        batch_valid = [f for f in batch_fids if f in VALID_SET]
        batch_valid_set = set(batch_valid)

        target = anchor + 30
        if target in batch_valid_set:
            anchors.append(target)
            anchor = target
        else:
            # 核心未命中 → 左侧保底区取最远合法帧
            left = sorted([f for f in batch_valid if f < target], reverse=True)
            if left:
                anchors.append(left[0])
                anchor = left[0]
            else:
                # 右侧贪婪区取最近合法帧
                right = sorted([f for f in batch_valid if f > target])
                if right:
                    anchors.append(right[0])
                    anchor = right[0]
                else:
                    anchor = anchor + 6  # 保守推进

    # fill remaining gaps
    g_batches, g_frames, final_anchors = fill_gaps(anchors, TOTAL_FRAMES)

    return {
        'name': 'B (sweet-30)',
        'phase1_batches': batches, 'phase1_frames': len(frames_processed),
        'gap_batches': g_batches, 'gap_frames': g_frames,
        'total_batches': batches + g_batches,
        'total_frames': len(frames_processed) + g_frames,
        'anchors': len(final_anchors),
        'max_gap': max((b - a for a, b in zip(final_anchors, final_anchors[1:])), default=0),
    }


# ═══════════════════════════════════════════════════════════
# 策略 C: 自适应步长甜心 (step 动态调整 20-40)
# ═══════════════════════════════════════════════════════════
def strategy_c():
    batches = 0
    frames_processed = set()
    anchors = []
    step = 30

    anchor = S0
    max_frame = TOTAL_FRAMES - 1

    while anchor < max_frame:
        offsets = sorted(set(
            [step - 18, step - 12, step - 6, step, step,
             step + 6, step + 12, step + 18]
        ))
        offsets = [d for d in offsets if d >= 6]

        batch_fids = [anchor + d for d in offsets if anchor + d <= max_frame]
        batch_fids = sorted(set(batch_fids))
        if not batch_fids:
            break

        batches += 1
        frames_processed.update(batch_fids)

        batch_valid = sorted([f for f in batch_fids if f in VALID_SET])
        batch_valid_set = set(batch_valid)

        target = anchor + step
        prev_step = step
        if target in batch_valid_set:
            anchors.append(target)
            prev_step = target - anchor
            anchor = target
        else:
            left = sorted([f for f in batch_valid if f < target], reverse=True)
            if left:
                anchors.append(left[0])
                prev_step = left[0] - anchor
                anchor = left[0]
            else:
                right = sorted([f for f in batch_valid if f > target])
                if right:
                    anchors.append(right[0])
                    prev_step = right[0] - anchor
                    anchor = right[0]
                else:
                    anchor = anchor + max(6, step // 3)

        # 自适应: 步长收敛到最近成功跳跃的平均值
        if prev_step < step - 5:
            step = max(20, step - 5)
        elif prev_step > step + 5:
            step = min(40, step + 5)

    g_batches, g_frames, final_anchors = fill_gaps(anchors, TOTAL_FRAMES)

    return {
        'name': 'C (adaptive)',
        'phase1_batches': batches, 'phase1_frames': len(frames_processed),
        'gap_batches': g_batches, 'gap_frames': g_frames,
        'total_batches': batches + g_batches,
        'total_frames': len(frames_processed) + g_frames,
        'anchors': len(final_anchors),
        'max_gap': max((b - a for a, b in zip(final_anchors, final_anchors[1:])), default=0),
    }


# ═══════════════════════════════════════════════════════════
# 分析 valid frame 分布特征
# ═══════════════════════════════════════════════════════════
def analyze_distribution():
    gaps = [b - a for a, b in zip(VALID_FRAMES, VALID_FRAMES[1:])]
    long_runs = []
    run_start = VALID_FRAMES[0]
    for i, g in enumerate(gaps):
        if g > 5:
            long_runs.append((run_start, VALID_FRAMES[i], VALID_FRAMES[i] - run_start))
            run_start = VALID_FRAMES[i + 1]
    long_runs.append((run_start, VALID_FRAMES[-1], VALID_FRAMES[-1] - run_start))

    print(f"有效帧总数: {len(VALID_FRAMES)}")
    print(f"帧范围: {VALID_FRAMES[0]} → {VALID_FRAMES[-1]} (跨度 {VALID_FRAMES[-1] - VALID_FRAMES[0]})")
    print(f"间距分布: min={min(gaps)} max={max(gaps)} "
          f"mean={sum(gaps)/len(gaps):.1f} median={sorted(gaps)[len(gaps)//2]}")
    print(f"连续片段 (>5帧间隔分割): {len(long_runs)} 段")
    for s, e, d in long_runs[:10]:
        marker = " ← S0" if s <= S0 <= e else ""
        print(f"  [{s:4d}, {e:4d}] 长 {d:4d} 帧{marker}")
    if len(long_runs) > 10:
        print(f"  ... 共 {len(long_runs)} 段")

    # 在 >S0 范围内有多少 valid 帧
    post_s0 = [f for f in VALID_FRAMES if f >= S0]
    print(f"S0={S0} 之后有效帧: {len(post_s0)} (跨度 {post_s0[-1] - post_s0[0]})")
    print()


# ═══════════════════════════════════════════════════════════
# Run
# ═══════════════════════════════════════════════════════════
analyze_distribution()

results = [strategy_a(), strategy_b(), strategy_c()]

print("=" * 80)
print(f"{'策略':20s} {'Phase1批次':>10s} {'Phase1帧':>8s} "
      f"{'补洞批次':>8s} {'补洞帧':>8s} {'总批次':>8s} {'总帧数':>8s} "
      f"{'锚点数':>6s} {'最大间隙':>8s}")
print("-" * 80)
for r in results:
    print(f"{r['name']:20s} {r['phase1_batches']:10d} {r['phase1_frames']:8d} "
          f"{r['gap_batches']:8d} {r['gap_frames']:8d} "
          f"{r['total_batches']:8d} {r['total_frames']:8d} "
          f"{r['anchors']:6d} {r['max_gap']:8d}")

print()
print("节省 (B vs A):")
a, b = results[0], results[1]
print(f"  总批次: {a['total_batches']} → {b['total_batches']} "
      f"({a['total_batches'] - b['total_batches']} fewer, "
      f"{100*(a['total_batches']-b['total_batches'])/a['total_batches']:.0f}%)")
print(f"  总帧数: {a['total_frames']} → {b['total_frames']} "
      f"({a['total_frames'] - b['total_frames']} fewer, "
      f"{100*(a['total_frames']-b['total_frames'])/a['total_frames']:.0f}%)")

print()
print("节省 (C vs A):")
c = results[2]
print(f"  总批次: {a['total_batches']} → {c['total_batches']} "
      f"({a['total_batches'] - c['total_batches']} fewer, "
      f"{100*(a['total_batches']-c['total_batches'])/a['total_batches']:.0f}%)")
print(f"  总帧数: {a['total_frames']} → {c['total_frames']} "
      f"({a['total_frames'] - c['total_frames']} fewer, "
      f"{100*(a['total_frames']-c['total_frames'])/a['total_frames']:.0f}%)")
