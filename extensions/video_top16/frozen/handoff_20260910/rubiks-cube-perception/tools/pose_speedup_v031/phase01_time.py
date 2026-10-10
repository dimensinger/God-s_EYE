"""Single-process alternating end-to-end pose timing for L0 and A0."""
import os
for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[name] = "1"

import json
import time

import cv2
import numpy as np

from tools.pose_speedup_v03.l0_retrieval import Index
from tools.pose_speedup_v03.l0_solver import predict
from tools.pose_speedup_v03.phase00 import lines
from .phase00 import INDEX, VALID, digest
from .phase01 import OUT, write


def main():
    cv2.setNumThreads(1)
    observations = list(lines(VALID / "observations.jsonl"))[:12]
    before = time.perf_counter()
    old = Index(INDEX)
    old_load_ms = 1000*(time.perf_counter()-before)
    before = time.perf_counter()
    revised = Index(OUT / "index.npz")
    new_load_ms = 1000*(time.perf_counter()-before)
    calls = {"old_L0":lambda record: predict(record, old),
             "A0":lambda record: predict(record, revised)}
    cold_calls = {}
    for name in calls:
        start = time.perf_counter()
        output = calls[name](observations[0])
        cold_calls[name] = dict(first_prediction_ms=1000*(time.perf_counter()-start),
                                candidates=len(output["candidates"]))
        write(OUT / "timing12_pair" / "cold_outputs" / f"{name}.json",
              dict(frame_key=observations[0]["frame_key"], prediction=output))
    for name in calls:
        for record in observations[:2]:
            calls[name](record)
    rows = []
    timing = OUT / "timing12_pair"
    for repeat in range(3):
        for i, record in enumerate(observations):
            names = ("old_L0", "A0") if (repeat+i) % 2 == 0 else ("A0", "old_L0")
            for name in names:
                start = time.perf_counter()
                prediction = calls[name](record)
                elapsed_ms = 1000*(time.perf_counter()-start)
                path = timing / "outputs" / name / f"{repeat}_{i:04d}.json"
                write(path, dict(frame_key=record["frame_key"], prediction=prediction))
                rows.append(dict(frame_key=record["frame_key"], repeat=repeat,
                                 variant=name, elapsed_ms=elapsed_ms,
                                 output_path=str(path), output_digest=digest(path),
                                 candidates=len(prediction["candidates"]),
                                 work_counts=prediction.get("work_counts")))
    write(timing / "measurements.json", rows)
    result = {name:dict(calls=36,
                        p50_ms=float(np.percentile([r["elapsed_ms"] for r in rows if r["variant"] == name], 50)),
                        p95_ms=float(np.percentile([r["elapsed_ms"] for r in rows if r["variant"] == name], 95)),
                        p99_ms=float(np.percentile([r["elapsed_ms"] for r in rows if r["variant"] == name], 99)),
                        max_ms=max(r["elapsed_ms"] for r in rows if r["variant"] == name),
                        over_100_ms=sum(r["elapsed_ms"] > 100 for r in rows if r["variant"] == name))
              for name in calls}
    result["design"] = dict(frames=12, repeats=3, order="alternating", single_process=True,
                             opencv_threads=cv2.getNumThreads(),
                             library_threads={name:os.environ[name] for name in
                                              ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS")},
                             old_index_load_ms=old_load_ms, A0_index_load_ms=new_load_ms,
                             cold_calls=cold_calls,
                             GT_loaded=False, full_outputs_saved=True)
    write(timing / "summary.json", result)


if __name__ == "__main__":
    main()
