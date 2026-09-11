"""Complete-entry, shuffled warm timing and correctness of projective templates."""
from __future__ import annotations

import argparse
from collections import Counter
import ctypes
import hashlib
import json
import os
from pathlib import Path
import platform
import sys
import time

import numpy as np
import scipy

from benchmark_cube_2x2_fixed_templates import cases, complete_roots, system_and_target
from cube_2x2_projective_template import ProjectiveTemplateBank, solve_projective_template_full


def blas_info():
    records = []
    for package, directory, prefix in (("scipy", "scipy.libs", "scipy_openblas"),
                                       ("numpy", "numpy.libs", "openblas")):
        root = Path(__import__(package).__file__).parent.parent / directory
        for path in root.glob("*openblas*.dll"):
            lib = ctypes.CDLL(str(path))
            record = dict(package=package, library=str(path))
            for key, suffix, restype in (("threads", "get_num_threads", ctypes.c_int),
                                          ("configuration", "get_config", ctypes.c_char_p)):
                for symbol in (f"{prefix}_{suffix}", f"{prefix}_{suffix}64_"):
                    if hasattr(lib, symbol):
                        fn = getattr(lib, symbol)
                        fn.restype = restype
                        value = fn()
                        record[key] = value.decode() if isinstance(value, bytes) else value
                        break
            records.append(record)
    return records


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--random", type=int, default=0)
    parser.add_argument("--seed", type=int, default=20260923)
    parser.add_argument("--repeats", type=int, default=7)
    parser.add_argument("--order-seed", type=int, default=20260911)
    parser.add_argument("--python", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.repeats < 1 or args.random < 0:
        parser.error("repeats must be positive and random count nonnegative")
    started = time.perf_counter()
    bank = ProjectiveTemplateBank()
    records, systems = [], []
    for index, fixture in enumerate(cases(args.random, args.seed)):
        system, target, _ = system_and_target(fixture)
        systems.append(system)
        first = time.perf_counter_ns()
        result, details = solve_projective_template_full(system, bank=bank, native=not args.python)
        first_ms = (time.perf_counter_ns()-first)/1e6
        norms = np.linalg.norm(result.roots, axis=1)
        error = np.min(np.linalg.norm(result.roots-target, axis=1) /
                       (1+np.maximum(norms, np.linalg.norm(target))))
        record = dict(index=index, label=fixture.label, layout=[r.index for r in fixture.corner_refs],
            ok=bool(error < 1e-7 and len(result.roots) == 32), gt_error=float(error),
            root_count=len(result.roots), complete_count=len(complete_roots(system, result.roots)),
            square_residual=float(np.max(result.residuals)), first_call_ms=first_ms,
            template=details.template_id, omitted=details.omitted_equation,
            permutation=details.permutation, attempts=details.attempts,
            warm_samples_ms=[])
        records.append(record)
    # Every recorded sample is one complete entry call, including input checks,
    # routing, coefficients, LU, eig, all-root recovery/refinement and rejection.
    # No per-case minimum/median enters the pooled p95.
    schedule = np.random.default_rng(args.order_seed).permutation(
        np.tile(np.arange(len(systems)), args.repeats))
    samples, fallback_count, retries = [], 0, 0
    for index in schedule:
        begin = time.perf_counter_ns()
        result, details = solve_projective_template_full(systems[index], bank=bank, native=not args.python)
        elapsed = (time.perf_counter_ns()-begin)/1e6
        records[index]["warm_samples_ms"].append(elapsed)
        samples.append(elapsed)
        fallback_count += details.template_id.startswith("fixed4:")
        retries += details.attempts-1
    summary = dict(cases=len(records), passed=sum(r["ok"] for r in records),
        random_seed=args.seed if args.random else None, native=not args.python,
        timing_scope="full solver entry; prebuilt equations; loaded bank; shuffled pooled warm samples",
        repeats=args.repeats, order_seed=args.order_seed, warm_samples=len(samples),
        p50_ms=float(np.median(samples)), p95_ms=float(np.percentile(samples, 95)),
        p99_ms=float(np.percentile(samples, 99)), max_ms=max(samples),
        first_call_p95_ms=float(np.percentile([r["first_call_ms"] for r in records], 95)),
        warm_retries=retries, warm_fixed4_fallbacks=fallback_count, dynamic_fallbacks=0,
        preflight_retries=sum(r["attempts"]-1 for r in records),
        templates=dict(Counter(r["template"] for r in records)),
        gt_error_max=max(r["gt_error"] for r in records),
        square_residual_max=max(r["square_residual"] for r in records),
        root_counts=sorted({r["root_count"] for r in records}),
        complete_counts=sorted({r["complete_count"] for r in records}),
        threads={k: os.environ.get(k) for k in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS")},
        blas=blas_info(), python=sys.version, numpy=np.__version__, scipy=scipy.__version__,
        platform=platform.platform(), cpu=os.environ.get("PROCESSOR_IDENTIFIER"),
        wall_seconds=time.perf_counter()-started)
    root = Path(__file__).parent
    files = [root/"cube_2x2_projective_template.py", root/"cube_2x2_fixed_template.py",
             Path(__file__), root/"native/cube_polish.c", root/"native/cube_polish.h",
             root/"native/cube_polish.py", root/"native/build_cube_polish.py",
             root/"reference/cube_2x2_projective_templates.npz",
             root/"reference/cube_2x2_fixed_templates.npz"]
    if not args.python:
        from native.cube_polish import DEFAULT_LIBRARY
        files.append(DEFAULT_LIBRARY)
    hashes = {str(path.relative_to(root)): hashlib.sha256(path.read_bytes()).hexdigest() for path in files}
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output/"benchmark.json").write_text(json.dumps(dict(summary=summary, records=records,
        timing_order=schedule.tolist(), source_sha256=hashes), indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)
    if summary["passed"] != len(records):
        raise SystemExit("projective correctness gate failed")


if __name__ == "__main__":
    main()
