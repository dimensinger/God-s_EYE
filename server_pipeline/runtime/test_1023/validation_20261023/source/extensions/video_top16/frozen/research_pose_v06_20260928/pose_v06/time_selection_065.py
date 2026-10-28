"""Paired, warm, single-process CPU timing for v0.6.5 selection only."""
from __future__ import annotations

import csv
import math
import os
import statistics
import sys
from pathlib import Path
from time import perf_counter

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

G = Path("D:/Projects/other/GodsEye")
for path in (
    G / "research_pose_v06_20260928",
    G / "research_pose_v05_20260927",
    G / "research_pose_v0421_20260927",
    G / "research_pose_v042_20260927",
    G / "research_pose_v041_20260927",
    G / "handoff_20260910/rubiks-cube-perception",
):
    if str(path) not in sys.path:
        sys.path.append(str(path))

from pose_v06.check_selection_065 import BaselineQueryView
from pose_v06.selection_065 import CompiledLookupIndex, FusedLookupIndex
from tools.pose_speedup_v05.baseline import (
    DATA, LIBRARY, TIMING_IDS, Context, canonical_reference_input,
    read_jsonl,
)
from modules.v057.composition import SelectionOptions, select_composed


def _p95(samples):
    values = sorted(samples)
    return values[math.ceil(.95 * len(values)) - 1]


def main():
    import cv2
    import numpy as np

    cv2.setNumThreads(1)
    observations = read_jsonl(DATA / "observations.jsonl")
    inputs = [(frame, canonical_reference_input(observations[frame]))
              for frame in TIMING_IDS]
    index = FusedLookupIndex(LIBRARY)
    reference = BaselineQueryView(index)
    first_version = CompiledLookupIndex.query
    class FirstVersionQueryView(BaselineQueryView):
        def query(self, *args, **kwargs):
            return first_version(self.index, *args, **kwargs)
    first = FirstVersionQueryView(index)
    context = Context()
    options = SelectionOptions(lookup=True, geometry_cache=True,
                               lazy_assignment=True)
    for _, observation in inputs:
        select_composed(observation, context, options, index=reference)
        select_composed(observation, context, options, index=first)
        select_composed(observation, context, options, index=index)

    rows = []
    for turn in range(1, 4):
        for frame, observation in inputs:
            variants = ("reference", "compiled", "fused")
            rotation = (frame + turn) % 3
            order = variants[rotation:] + variants[:rotation]
            for which in order:
                started = perf_counter()
                stats = {}
                select_composed(
                    observation, context, options, statistics=stats,
                    index={"reference": reference,
                           "compiled": first,
                           "fused": index}[which])
                rows.append(dict(turn=turn, frame=frame, which=which,
                                 ms=(perf_counter() - started) * 1000.0,
                                 coarse_ms=stats.get("coarse_pool_ms"),
                                 preparation_ms=stats.get("prepare_pool_ms"),
                                 bound_ms=stats.get("bound_ms"),
                                 queue_ms=stats.get("queue_ms"),
                                 exact_ms=stats.get("exact_ms"),
                                 lookup_entries=(stats.get("lookup") or {}).get("visited_entries"),
                                 exact_rescored=(stats.get("lookup") or {}).get("exact_rescored"),
                                 assignment_calls=stats.get("exact_assignments")))
    out = G / "research_pose_v06_20260928/artifacts/065"
    out.mkdir(parents=True, exist_ok=True)
    with (out / "paired_timing20_v2.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=tuple(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    for which in ("reference", "compiled", "fused"):
        for turn in range(1, 4):
            samples = [row["ms"] for row in rows
                       if row["which"] == which and row["turn"] == turn]
            print(which, turn, "p50", statistics.median(samples),
                  "p95", _p95(samples))


if __name__ == "__main__":
    main()
