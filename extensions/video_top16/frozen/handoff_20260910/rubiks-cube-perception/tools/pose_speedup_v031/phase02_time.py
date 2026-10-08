"""Single-process alternating A0/B1 timing with exact outputs saved."""
import os
for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[name] = "1"

import time
import cv2
import numpy as np

from tools.pose_speedup_v03.l0_retrieval import Index
from .phase01_eval import predict_traced
from tools.pose_speedup_v03.phase00 import lines
from .phase00 import VALID, RUN, digest
from .phase01 import OUT as A0, write
from .b1_retrieval import B1Index

OUT = RUN / "phase02/B1/timing12_pair"


def main():
    cv2.setNumThreads(1)
    records = list(lines(VALID / "observations.jsonl"))[:12]
    before = time.perf_counter()
    a0 = Index(A0 / "index.npz")
    a0_load = 1000*(time.perf_counter()-before)
    before = time.perf_counter()
    b1 = B1Index(A0 / "index.npz")
    b1_load = 1000*(time.perf_counter()-before)
    calls = {"A0":lambda record: predict_traced(record, a0),
             "B1":lambda record: predict_traced(record, b1)}
    cold = {}
    for name in calls:
        before = time.perf_counter()
        output, events, stage_ms = calls[name](records[0])
        cold[name] = 1000*(time.perf_counter()-before)
        write(OUT / "cold_outputs" / f"{name}.json", dict(frame_key=records[0]["frame_key"], prediction=output,
              candidate_trace=events, stage_ms=stage_ms))
    for name in calls:
        for record in records[:2]: calls[name](record)
    rows = []
    for repeat in range(3):
        for i,record in enumerate(records):
            names = ("A0", "B1") if (repeat+i)%2 == 0 else ("B1", "A0")
            for name in names:
                before = time.perf_counter()
                output, events, stage_ms = calls[name](record)
                elapsed = 1000*(time.perf_counter()-before)
                path = OUT / "outputs" / name / f"{repeat}_{i:04d}.json"
                write(path, dict(frame_key=record["frame_key"], prediction=output,
                                 candidate_trace=events, stage_ms=stage_ms))
                rows.append(dict(frame_key=record["frame_key"], variant=name, repeat=repeat,
                                 elapsed_ms=elapsed, candidates=len(output["candidates"]),
                                 work_counts=output.get("work_counts"),
                                 stage_ms=stage_ms,
                                 screening=None if name == "A0" else b1.last_trace,
                                 output_path=str(path), output_digest=digest(path)))
    write(OUT / "measurements.json", rows)
    summary = {name:dict(calls=36,
                         p50_ms=float(np.percentile([x["elapsed_ms"] for x in rows if x["variant"]==name],50)),
                         p95_ms=float(np.percentile([x["elapsed_ms"] for x in rows if x["variant"]==name],95)),
                         p99_ms=float(np.percentile([x["elapsed_ms"] for x in rows if x["variant"]==name],99)),
                         max_ms=max(x["elapsed_ms"] for x in rows if x["variant"]==name),
                         over_100_ms=sum(x["elapsed_ms"]>100 for x in rows if x["variant"]==name))
               for name in calls}
    summary["design"] = dict(frames=12, repeats=3, single_process=True, order="alternating",
                              opencv_threads=cv2.getNumThreads(),
                              library_threads={name:os.environ[name] for name in
                                               ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS")},
                              load_ms={"A0":a0_load,"B1":b1_load}, cold_first_prediction_ms=cold,
                              GT_loaded=False, full_outputs_saved=True)
    write(OUT / "summary.json", summary)


if __name__ == "__main__": main()
