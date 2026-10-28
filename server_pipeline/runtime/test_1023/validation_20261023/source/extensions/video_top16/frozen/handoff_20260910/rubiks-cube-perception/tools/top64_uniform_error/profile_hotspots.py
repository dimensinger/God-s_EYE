"""M0 hotspot profiler: cProfile a few frames of solve_observation.

零改动采样：不改任何源文件，直接对 solve_observation 做函数级剖析，把
initial_ms 里那 ~92% 的后处理拆到 split/kabsch/project/match 一级。

用法（从仓库根目录）：
    python -m tools.top64_uniform_error.profile_hotspots \
        --input artifacts/.../observations_eloc.jsonl \
        --contract artifacts/.../run_first/run_contract.json \
        --limit 2

输出三部分：
  1. 无剖析的干净墙钟阶段切分（solve_observation 自带的 timings/profile）；
  2. cProfile 按累计时间 top-N；
  3. cProfile 按自身时间 top-N。
"""
from __future__ import annotations
import argparse, cProfile, io, json, pstats, time
from pathlib import Path

from .solver import solve_observation


def _load_records(input_path: Path, limit: int):
    lines = [x for x in input_path.read_text(encoding="utf-8").splitlines() if x.strip()]
    return [json.loads(x) for x in lines[:limit]]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", type=Path, required=True)
    ap.add_argument("--contract", type=Path, required=True)
    ap.add_argument("--limit", type=int, default=2)
    ap.add_argument("--top", type=int, default=30)
    ap.add_argument("--route-mode", default=None)
    args = ap.parse_args()

    contract = json.loads(args.contract.read_text(encoding="utf-8"))
    cfg = dict(contract["config"])
    if args.route_mode is not None:
        cfg["route_mode"] = args.route_mode
    records = _load_records(args.input, args.limit)

    # 1) 干净墙钟阶段切分（无剖析器开销）
    print("=== clean wall-clock phase split ===", flush=True)
    for record in records:
        t0 = time.perf_counter()
        result = solve_observation(record, cfg)
        wall = 1000 * (time.perf_counter() - t0)
        print(json.dumps({
            "frame_key": record["frame_key"],
            "wall_ms": round(wall, 1),
            "timings": result["timings"],
            "work_counts": result["work_counts"],
            "profile": result["profile"],
        }), flush=True)

    # 2) cProfile 累计时间视图
    profiler = cProfile.Profile()
    profiler.enable()
    for record in records:
        solve_observation(record, cfg)
    profiler.disable()

    stream = io.StringIO()
    pstats.Stats(profiler, stream=stream).sort_stats("cumulative").print_stats(args.top)
    print("\n=== cProfile by cumulative ===", flush=True)
    print(stream.getvalue(), flush=True)

    stream = io.StringIO()
    pstats.Stats(profiler, stream=stream).sort_stats("tottime").print_stats(args.top)
    print("=== cProfile by self (tottime) ===", flush=True)
    print(stream.getvalue(), flush=True)


if __name__ == "__main__":
    main()
