"""Warm serial CPU baseline timing on the exact 20 preselected frames."""
from __future__ import annotations

import csv
import json
import os
import platform
import statistics
import time
from pathlib import Path

for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[key] = "1"

import cv2
import numpy as np

from .baseline import (Context, DATA, LIBRARY, TIMING_IDS, prepare_legacy_config,
                       read_jsonl, refine, select)

OUT = Path(__file__).resolve().parents[2] / "artifacts/v0.5.1/run001"


def quantile_95(values):
    return float(np.percentile(values, 95))


def main():
    prepare_legacy_config()
    cv2.setNumThreads(1)
    context = Context()
    loading_start = time.perf_counter()
    observations = read_jsonl(DATA / "observations.jsonl")
    core = np.load(LIBRARY / "core.npy", mmap_mode="r")
    xy = np.load(LIBRARY / "xy.npy", mmap_mode="r")
    mask = np.load(LIBRARY / "mask.npy", mmap_mode="r")
    assert core.shape == (294912, 6)
    assert xy.shape == (294912, 14, 2)
    assert mask.shape == (294912, 14)
    loading_ms = (time.perf_counter() - loading_start) * 1000
    for i in (0, 2):
        starts, _ = select(observations[i], context)
        refine(observations[i], starts, context)
    outpath = OUT / "timing_reference.csv"
    OUT.mkdir(parents=True, exist_ok=True)
    done = set()
    if outpath.exists():
        with outpath.open(newline="", encoding="utf-8") as source:
            done = {(int(row["round"]), int(row["frame_index"])) for row in csv.DictReader(source)}
    with outpath.open("a", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=("round", "frame_index", "select_ms", "refine_ms", "total_ms", "starts", "candidates"))
        if not done:
            writer.writeheader(); stream.flush()
        for round_number in range(1, 4):
            for i in TIMING_IDS:
                if (round_number, i) in done:
                    continue
                start = time.perf_counter()
                starts, selection = select(observations[i], context)
                after_select = time.perf_counter()
                prediction = refine(observations[i], starts, context)
                stop = time.perf_counter()
                assert selection["scan_items"] == 294912
                writer.writerow(dict(round=round_number, frame_index=i,
                    select_ms=(after_select-start)*1000, refine_ms=(stop-after_select)*1000,
                    total_ms=(stop-start)*1000, starts=len(starts), candidates=len(prediction["candidates"])))
                stream.flush()
                print(f"SERIAL round={round_number} frame={i} ms={(stop-start)*1000:.2f}", flush=True)
    with outpath.open(newline="", encoding="utf-8") as source:
        rows = list(csv.DictReader(source))
    assert len(rows) == 60
    per_round = {}
    for round_number in range(1, 4):
        part = [r for r in rows if int(r["round"]) == round_number]
        per_round[round_number] = {field: {
            "p50_ms":float(np.median([float(r[field]) for r in part])),
            "p95_ms":quantile_95([float(r[field]) for r in part]),
            "max_ms":max(float(r[field]) for r in part)}
            for field in ("select_ms", "refine_ms", "total_ms")}
    report = dict(version="0.5.1", library=str(LIBRARY), loading_ms=loading_ms,
        environment=dict(platform=platform.platform(), machine=platform.machine(),
            processor=platform.processor(), python=platform.python_version(),
            thread_variables={key:os.environ[key] for key in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS")},
            cv2_threads=cv2.getNumThreads(), power_mode="not_programmatically_confirmed"),
        frame_indices=list(TIMING_IDS), runs=3, per_round=per_round,
        note="Single-process warm serial; input file read and GT judging excluded; no competing evaluation expected by coordination.")
    (OUT / "timing_reference_summary.json").write_text(json.dumps(report,indent=2),encoding="utf-8")
    print(json.dumps(per_round, indent=2), flush=True)


if __name__ == "__main__":
    main()
