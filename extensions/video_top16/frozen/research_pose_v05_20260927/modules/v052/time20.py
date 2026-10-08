"""One warm serial 20-frame comparison under the v0.5.1 timing settings."""

import csv
import json
import os
import platform
import sys
import time
from pathlib import Path

for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[key] = "1"

import cv2
import numpy as np

ROOT = Path("D:/Projects/other/GodsEye")
for path in (
    ROOT / "handoff_20260910/rubiks-cube-perception",
    ROOT / "research_pose_v041_20260927",
    ROOT / "research_pose_v042_20260927",
    ROOT / "research_pose_v0421_20260927",
    ROOT / "research_pose_v05_20260927",
):
    sys.path.insert(0, str(path))

from tools.pose_speedup_v05.baseline import (Context, DATA, LIBRARY, TIMING_IDS,
                                              prepare_legacy_config, read_jsonl, refine)

prepare_legacy_config()
from geometry_cache import select_B_cached

OUT = Path(__file__).resolve().parent / "artifacts" / "timing20"


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    cv2.setNumThreads(1)
    context = Context()
    observations = read_jsonl(DATA / "observations.jsonl")
    np.load(LIBRARY / "core.npy", mmap_mode="r")
    np.load(LIBRARY / "xy.npy", mmap_mode="r")
    np.load(LIBRARY / "mask.npy", mmap_mode="r")
    for index in (0, 2):
        starts, _ = select_B_cached(observations[index], LIBRARY)
        refine(observations[index], starts, context)
    outpath = OUT / "timing_near_pi.csv"
    done = {}
    if outpath.exists():
        with outpath.open(newline="", encoding="utf-8") as stream:
            done = {int(row["frame_index"]): row for row in csv.DictReader(stream)}
    with outpath.open("a", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=("frame_index", "select_ms", "refine_ms", "total_ms", "starts", "candidates"))
        if not done:
            writer.writeheader(); stream.flush()
        for index in TIMING_IDS:
            if index in done:
                continue
            start = time.perf_counter()
            starts, selection = select_B_cached(observations[index], LIBRARY)
            selected = time.perf_counter()
            prediction = refine(observations[index], starts, context)
            finished = time.perf_counter()
            assert selection["scan_items"] == 294912
            writer.writerow(dict(frame_index=index, select_ms=(selected-start)*1000,
                                 refine_ms=(finished-selected)*1000, total_ms=(finished-start)*1000,
                                 starts=len(starts), candidates=len(prediction["candidates"])))
            stream.flush()
            print(f"v052 timing {len(done)+1}/{len(TIMING_IDS)} frame={index} total_ms={(finished-start)*1000:.1f}", flush=True)
            done[index] = True
    with outpath.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == len(TIMING_IDS)
    reference_path = ROOT / "research_pose_v05_20260927/artifacts/v0.5.1/run001/timing_reference.csv"
    with reference_path.open(newline="", encoding="utf-8") as stream:
        reference = {int(row["frame_index"]): row for row in csv.DictReader(stream) if row["round"] == "1"}
    report = {
        "version": "0.5.2",
        "comparison": "R0 round 1, same preselected 20 frames",
        "frames": list(TIMING_IDS),
        "environment": dict(platform=platform.platform(), python=platform.python_version(),
                            threads={key: os.environ[key] for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS")},
                            cv2_threads=cv2.getNumThreads()),
        "v052": {},
        "R0": {},
    }
    for key in ("select_ms", "refine_ms", "total_ms"):
        values = [float(row[key]) for row in rows]
        old = [float(reference[index][key]) for index in TIMING_IDS]
        report["v052"][key] = {"p50": float(np.median(values)), "p95": float(np.percentile(values, 95)), "max": max(values)}
        report["R0"][key] = {"p50": float(np.median(old)), "p95": float(np.percentile(old, 95)), "max": max(old)}
    (OUT / "summary_near_pi.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
