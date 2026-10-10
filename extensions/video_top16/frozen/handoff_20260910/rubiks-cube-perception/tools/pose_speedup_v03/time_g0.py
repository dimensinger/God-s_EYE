"""Single-process warm timing of the complete G0 pose call on registered frames."""
import os
for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[name] = "1"

import json
import time
import argparse
from pathlib import Path

import cv2
import numpy as np

from .g0 import predict
from .phase00 import LEGACY, ROOT, V2, lines
from .run_g0 import G1_LIMITS

BASE = ROOT / "artifacts/pose_speedup_v03/20260925_run001/phase02"
DATA = LEGACY / "artifacts/pose_mixed_joint_v1/20260923_run001/p0/consistent_visibility_500_v1"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--variant", choices=["G0", "G1"], default="G0")
    args = parser.parse_args()
    limits = None if args.variant == "G0" else G1_LIMITS
    out = BASE / args.variant
    cv2.setNumThreads(1)
    keys = json.loads((V2 / "visibility_prepared/timing12/config.json").read_text())["frames"]
    records = {x["frame_key"]: x for x in lines(DATA / "observations.jsonl")}
    if len(keys) != 12 or any(k not in records for k in keys):
        raise RuntimeError("Registered timing inputs unavailable")
    for key in keys[:3]:
        predict(records[key], limits)
    rows = []
    for repeat in range(3):
        ordered = keys if repeat % 2 == 0 else list(reversed(keys))
        for key in ordered:
            start = time.perf_counter()
            result = predict(records[key], limits)
            wall_ms = (time.perf_counter()-start)*1000
            rows.append(dict(frame_key=key, repeat=repeat,
                             elapsed_ms=wall_ms,
                             internal_ms=result["timings"]["total_ms"],
                             candidates=len(result["candidates"]),
                             empty=result["status"] != "EXPERIMENTAL",
                             roi_runs=result["roi_runs"],
                             unallocated_ms=result["timings"]["total_ms"]-
                               sum((r.get("elapsed_ms") or 0) for r in result["roi_runs"])))
        print(f"{args.variant} timing round {repeat+1}/3 complete", flush=True)
    times = [r["elapsed_ms"] for r in rows]
    summary = dict(frames=12, rounds=3, calls=len(rows),
                   p50_ms=float(np.percentile(times, 50)),
                   p95_ms=float(np.percentile(times, 95)),
                   p99_ms=float(np.percentile(times, 99)),
                   max_ms=float(max(times)),
                   over_100_ms=sum(t>100 for t in times),
                   openblas_threads=os.environ["OPENBLAS_NUM_THREADS"],
                   opencv_threads=cv2.getNumThreads(),
                   gt_loaded=False, parallel=False,
                   warning="Timing-only sample; quality assessed separately")
    out.mkdir(parents=True, exist_ok=True)
    with (out / "timing12.jsonl").open("w", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    (out / "timing12_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
