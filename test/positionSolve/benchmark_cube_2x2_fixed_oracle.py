"""固定模板与同一方形子系统的同伦32复根双向匹配；另验完整七式集合。"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import tempfile
import time

import numpy as np

from benchmark_cube_2x2_fixed_templates import cases, system_and_target, set_error, complete_roots
from cube_2x2_all_roots import _parse_batch_output
from cube_2x2_fixed_template import solve_fixed_template_full


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--julia-bin", type=Path, required=True)
    parser.add_argument("--julia-project", type=Path, default=Path(__file__).parent / "julia")
    parser.add_argument("--julia-depot", type=Path, required=True)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--random", type=int, default=0)
    parser.add_argument("--seed", type=int, default=20260929)
    parser.add_argument("--output", type=Path, default=Path(__file__).parent / "output" / "fixed_oracle")
    args = parser.parse_args()
    if args.random < 0 or (args.limit is not None and args.limit < 1):
        parser.error("--random must be nonnegative and --limit must be positive")
    fixtures = cases(args.random, args.seed)[:args.limit]
    systems, fixed_results, diagnostics, targets = [], [], [], []
    started = time.perf_counter()
    with tempfile.TemporaryDirectory(prefix="fixed_cube_oracle_") as directory:
        paths = []
        for i, fixture in enumerate(fixtures):
            system, target, _ = system_and_target(fixture)
            result, detail = solve_fixed_template_full(system)
            systems.append(system)
            targets.append(target)
            fixed_results.append(result)
            diagnostics.append(detail)
            path = Path(directory) / f"system_{i:04d}.txt"
            system.write_sparse_text(path)
            with path.open("a", encoding="utf-8") as handle:
                handle.write(f"# OMIT_DISTANCE {detail.omitted_equation + 1}\n")
            paths.append(str(path))
        environment = dict(os.environ, JULIA_DEPOT_PATH=str(args.julia_depot.resolve()))
        manifest = Path(directory) / "systems.txt"
        manifest.write_text("\n".join(paths) + "\n", encoding="utf-8")
        command = [str(args.julia_bin.resolve()), "--project=" + str(args.julia_project.resolve()),
                   str(Path(__file__).with_name("cube_2x2_all_roots.jl").resolve()),
                   "--system-list", str(manifest)]
        process = subprocess.run(command, capture_output=True, text=True, encoding="utf-8",
                                 errors="replace", env=environment, timeout=1800)
        args.output.mkdir(parents=True, exist_ok=True)
        (args.output / "oracle_stdout.txt").write_text(process.stdout, encoding="utf-8")
        (args.output / "oracle_stderr.txt").write_text(process.stderr, encoding="utf-8")
        if process.returncode:
            raise RuntimeError(process.stderr[-6000:])
        stats, roots = _parse_batch_output(process.stdout, len(fixtures))
    records = []
    root_archive = {}
    for i, (fixture, system, target, fixed, detail, stat, oracle) in enumerate(
            zip(fixtures, systems, targets, fixed_results, diagnostics, stats, roots)):
        oracle = np.asarray(oracle)
        square_error = set_error(fixed.roots, oracle)
        complete_error = set_error(complete_roots(system, fixed.roots), complete_roots(system, oracle))
        gt_error = float(np.min(np.linalg.norm(fixed.roots - target, axis=1) /
                                (1 + np.maximum(np.linalg.norm(fixed.roots, axis=1), np.linalg.norm(target)))))
        records.append(dict(index=i, label=fixture.label, template=detail.template_id,
                            omitted=detail.omitted_equation, attempts=detail.attempts,
                            square_count=len(oracle), square_set_error=square_error,
                            complete_count=len(complete_roots(system, oracle)), complete_set_error=complete_error,
                            gt_error=gt_error, failed_paths=stat.paths_failed,
                            at_infinity=stat.paths_at_infinity, singular=stat.singular_roots,
                            passed=(square_error < 1e-7 and complete_error < 1e-7 and gt_error < 1e-7 and
                                    stat.paths_failed == 0 and len(oracle) == 32)))
        root_archive[f"fixed_{i}"] = fixed.roots
        root_archive[f"oracle_{i}"] = oracle
    summary = dict(cases=len(records), passed=sum(r["passed"] for r in records),
                   square_set_error_max=max(r["square_set_error"] for r in records),
                   complete_set_error_max=max(r["complete_set_error"] for r in records),
                   failed_paths=sum(r["failed_paths"] for r in records),
                   wall_seconds=time.perf_counter() - started)
    np.savez_compressed(args.output / "roots.npz", **root_archive)
    (args.output / "benchmark.json").write_text(json.dumps(dict(summary=summary, records=records), indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    if summary["passed"] != len(records):
        print(json.dumps([r for r in records if not r["passed"]], indent=2))
        raise SystemExit("fixed/homotopy root set gate failed")


if __name__ == "__main__":
    main()
