"""Drift-normalized timing comparison between two predictions.jsonl runs.

单帧墙钟在不同日期的机器负载下可漂移 30-40%，直接相减会误判。这里用某个
优化"没碰过的阶段"（如 refine/local/fill_select）估出当日漂移系数，再据此
归一化优化目标阶段（如 initial），得到与机器状态解耦的加速比。

用法：
    python -m tools.top64_uniform_error.compare_timings \
        --baseline artifacts/.../run_first/predictions.jsonl \
        --current  artifacts/.../run_first_L0full/predictions.jsonl \
        --target initial_ms \
        --drift-phases refine_ms local_ms fill_select_ms
"""
from __future__ import annotations
import argparse, json
from pathlib import Path

ALL_PHASES = ("initial_ms", "refine_ms", "local_ms", "fill_select_ms", "total_ms")


def _timings(path: Path) -> dict[str, dict[str, float]]:
    out: dict[str, dict[str, float]] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        out[row["frame_key"]] = row.get("timings", {})
    return out


def _mean(xs: list[float]) -> float:
    return sum(xs) / len(xs) if xs else float("nan")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--baseline", type=Path, required=True)
    ap.add_argument("--current", type=Path, required=True)
    ap.add_argument("--target", default="initial_ms")
    ap.add_argument("--drift-phases", nargs="+", default=["refine_ms", "local_ms", "fill_select_ms"])
    args = ap.parse_args()

    base = _timings(args.baseline)
    curr = _timings(args.current)
    keys = [k for k in curr if k in base]
    if not keys:
        raise SystemExit("no common frames")

    print(f"common frames: {len(keys)}\n")
    print(f"{'phase':16s} {'baseline':>10s} {'current':>10s} {'delta':>8s}")
    for phase in ALL_PHASES:
        b = _mean([base[k].get(phase, float("nan")) for k in keys])
        c = _mean([curr[k].get(phase, float("nan")) for k in keys])
        d = (c - b) / b * 100 if b else float("nan")
        print(f"{phase:16s} {b:10.1f} {c:10.1f} {d:+7.1f}%")

    # 漂移系数：目标阶段之外的阶段，L0 未改动，它们的相对变化即为机器漂移
    drift_b = _mean([base[k].get(p, float("nan")) for k in keys for p in args.drift_phases])
    drift_c = _mean([curr[k].get(p, float("nan")) for k in keys for p in args.drift_phases])
    drift = drift_c / drift_b if drift_b else 1.0
    print(f"\ndrift factor (untouched phases): {drift:.3f}x")

    tb = _mean([base[k].get(args.target, float("nan")) for k in keys])
    tc = _mean([curr[k].get(args.target, float("nan")) for k in keys])
    expected = tb * drift
    speedup = expected / tc if tc else float("nan")
    print(f"{args.target}: baseline {tb:.1f}ms -> current {tc:.1f}ms")
    print(f"  drift-normalized expected (no effect): {expected:.1f}ms")
    print(f"  drift-normalized speedup: {speedup:.2f}x")


if __name__ == "__main__":
    main()
