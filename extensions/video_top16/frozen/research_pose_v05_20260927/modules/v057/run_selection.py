"""Resumable R0-equivalence and warm selection timing for the composed selector.

This runner never invokes pose refinement, GT judgment or a GPU. It stops on
the first mismatch. The full-500 pass is allowed only after fixed-100 passes.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from tools.pose_speedup_v05.baseline import (BASE, Context, DATA, TIMING_IDS,
                                            fixed_100, read_json, read_jsonl)
from tools.pose_speedup_v05.lookup_v053 import ReverseLookupIndex
from .composition import SelectionOptions, select_composed

OUT = Path(__file__).resolve().parents[2] / "artifacts/v0.5.7/selection_run001"
OPTIONS = SelectionOptions(lookup=True, geometry_cache=True, lazy_assignment=True)


def _write(path: Path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2,
                               allow_nan=False), encoding="utf-8")
    temp.replace(path)


def _one(frame: int, observation: dict, reference: dict,
         context: Context, index: ReverseLookupIndex):
    stats = {}
    began = time.perf_counter()
    starts, selection = select_composed(observation, context, OPTIONS,
                                         index=index, statistics=stats)
    elapsed_ms = (time.perf_counter() - began) * 1000
    ids_equal = selection.get("template_ids") == reference["selection"].get("template_ids")
    left = np.asarray(starts, dtype=np.float64).reshape(-1, 8)
    right = np.asarray(reference["starts"], dtype=np.float64).reshape(-1, 8)
    count_equal = left.shape == right.shape
    starts_equal = count_equal and np.array_equal(left, right)
    return dict(frame_index=frame, frame_key=observation["frame_key"],
                ids_equal=ids_equal, starts_equal=bool(starts_equal),
                max_parameter_difference=float(np.max(np.abs(left-right))) if count_equal and len(left) else None,
                template_ids=selection.get("template_ids", []),
                elapsed_ms=elapsed_ms, phases=stats)


def run_equivalence(mode: str):
    context = Context()
    observations = read_jsonl(DATA / "observations.jsonl")
    if len(observations) != 500:
        raise ValueError("Expected 500 observations")
    index = ReverseLookupIndex(context.library)
    ids = fixed_100() if mode == "fixed100" else tuple(range(500))
    if mode == "full500":
        summary = OUT / "fixed100_summary.json"
        if not summary.exists() or not read_json(summary).get("all_equal"):
            raise RuntimeError("Fixed-100 selection equivalence must pass first")
    times = []
    began = time.perf_counter()
    for count, frame in enumerate(ids, 1):
        path = OUT / mode / f"{frame:04d}.json"
        row = read_json(path) if path.exists() else None
        if row is None:
            reference = read_json(BASE / "pose/B" / f"{frame:04d}.json")
            row = _one(frame, observations[frame], reference, context, index)
            _write(path, row)
        if not row["ids_equal"] or not row["starts_equal"]:
            raise AssertionError(f"Frame {frame}: combined selector changed R0 starts; {path}")
        times.append(row["elapsed_ms"])
        if count % 10 == 0 or count == len(ids):
            print(f"{mode}: {count}/{len(ids)} checked; latest frame {frame}", flush=True)
    result = dict(mode=mode, n=len(ids), all_equal=True,
                  index_build_ms=index.startup_ms,
                  pass_wall_seconds=time.perf_counter()-began,
                  selection_median_ms=float(np.median(times)),
                  selection_p95_ms=float(np.quantile(times, .95)),
                  note="Equivalence run includes per-frame JSON writes; not formal warm latency")
    _write(OUT / f"{mode}_summary.json", result)
    print(json.dumps(result, ensure_ascii=False), flush=True)


def run_warm20():
    if not (OUT / "full500_summary.json").exists():
        raise RuntimeError("Full 500 selection equivalence must pass first")
    observations = read_jsonl(DATA / "observations.jsonl")
    context = Context()
    index = ReverseLookupIndex(context.library)
    for frame in TIMING_IDS:
        select_composed(observations[frame], context, OPTIONS, index=index)
    rows = []
    for run in (1, 2, 3):
        for frame in TIMING_IDS:
            stats = {}
            start = time.perf_counter()
            starts, selection = select_composed(observations[frame], context, OPTIONS,
                                                 index=index, statistics=stats)
            ms = (time.perf_counter() - start) * 1000
            rows.append(dict(run=run, frame_index=frame, total_ms=ms,
                             candidates=len(starts), phases=stats))
        print(f"warm20: {run}/3", flush=True)
    result = dict(index_build_ms=index.startup_ms, rows=rows,
                  per_run={str(run):dict(p50_ms=float(np.quantile([r["total_ms"] for r in rows if r["run"]==run],.5)),
                                         p95_ms=float(np.quantile([r["total_ms"] for r in rows if r["run"]==run],.95)),
                                         max_ms=max(r["total_ms"] for r in rows if r["run"]==run))
                           for run in (1,2,3)},
                  note="Selection only; index built before warm timing; no pose refinement")
    _write(OUT / "warm20.json", result)
    print(json.dumps({"index_build_ms":result["index_build_ms"],
                      "per_run":result["per_run"]}, ensure_ascii=False), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("fixed100", "full500", "warm20"))
    args = parser.parse_args()
    if args.mode == "warm20":
        run_warm20()
    else:
        run_equivalence(args.mode)


if __name__ == "__main__":
    main()
