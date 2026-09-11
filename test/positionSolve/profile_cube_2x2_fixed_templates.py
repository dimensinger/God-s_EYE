"""固定模板 warm CPU 剖析；剖析器耗时不作为延迟验收结果。"""
from __future__ import annotations

import argparse
import cProfile
import json
from pathlib import Path
import pstats

from benchmark_cube_2x2_fixed_templates import cases, system_and_target
from cube_2x2_fixed_template import FixedTemplateBank, solve_fixed_template_full


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=Path(__file__).parent / "output" / "fixed_profile")
    args = parser.parse_args()
    bank = FixedTemplateBank()
    systems = [system_and_target(f)[0] for f in cases()]
    for system in systems:
        solve_fixed_template_full(system, bank=bank)
    profiler = cProfile.Profile()
    profiler.enable()
    for _ in range(3):
        for system in systems:
            solve_fixed_template_full(system, bank=bank)
    profiler.disable()
    stats = pstats.Stats(profiler)
    records = []
    for (filename, line, name), (_, calls, exclusive, cumulative, _) in stats.stats.items():
        records.append(dict(file=Path(filename).name, line=line, function=name, calls=calls,
                            exclusive_seconds=exclusive, cumulative_seconds=cumulative))
    records.sort(key=lambda r: r["exclusive_seconds"], reverse=True)
    report = dict(solves=len(systems)*3, profiled_seconds=stats.total_tt, functions=records[:30])
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "profile.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    stats.sort_stats("tottime").print_stats(15)


if __name__ == "__main__":
    main()
