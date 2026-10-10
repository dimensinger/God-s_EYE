"""Single-process validation-input latency check, without geometric judging."""
from __future__ import annotations

import argparse
import json
import os
from time import perf_counter

import cv2
import numpy as np

from .dataset_067 import OUT as INPUT, WORK, write_json
from .pipeline_067 import Pipeline


def read_jsonl(path):
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--passes", type=int, choices=(1, 2), required=True)
    args = parser.parse_args()
    if os.getenv("OPENBLAS_NUM_THREADS") != "1" or os.getenv("OMP_NUM_THREADS") != "1":
        raise RuntimeError("Single-thread timing environment required")
    cv2.setNumThreads(1)
    observations = sum((read_jsonl(INPUT / "validation" / f"chunk_{i:03d}" /
                                   "observations.jsonl") for i in range(2)), [])
    ids = np.random.default_rng(2026092872).choice(1000, 100, replace=False)
    pipe = Pipeline.from_files(WORK / "artifacts/066/final_config.json",
                               WORK / "artifacts/067/model/best.pt", args.passes)
    for index in ids[:20]:
        pipe.infer(observations[int(index)])
    values = []
    for index in ids:
        started = perf_counter()
        _, _, times = pipe.infer(observations[int(index)])
        values.append({"frame_index": int(index), "wall_ms": (perf_counter()-started)*1000,
                       **times})
    out = {"kind": "single_process_validation_100_diagnostic",
           "passes": args.passes, "sample_seed": 2026092872,
           "frames": len(values), "warmup_frames": 20,
           "total_p50_ms": float(np.percentile([v["total_ms"] for v in values], 50)),
           "total_p95_ms": float(np.percentile([v["total_ms"] for v in values], 95)),
           "select_p95_ms": float(np.percentile([v["select_ms"] for v in values], 95)),
           "adjust_p95_ms": float(np.percentile([v["adjust_ms"] for v in values], 95)),
           "official_dev500_timing": False}
    write_json(WORK / "artifacts/067/eval" / f"validation_pass{args.passes}" /
               "single_process_latency100.json", out)
    print(json.dumps(out, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
