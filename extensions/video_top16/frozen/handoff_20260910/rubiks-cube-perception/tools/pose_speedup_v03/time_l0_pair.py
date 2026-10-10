"""Clean paired L0/G1 pose timing on the same held-out observations."""
import os
for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[name] = "1"

import json
import time

import cv2
import numpy as np

from .g0 import predict as geometry_predict
from .l0_retrieval import Index, RUN
from .l0_solver import predict as model_predict
from .run_g0 import G1_LIMITS
from .phase00 import lines


def main():
    cv2.setNumThreads(1)
    records = list(lines(RUN / "validation256/observations.jsonl"))[:12]
    if len(records) != 12:
        raise RuntimeError("Fixed validation timing subset missing")
    index = Index(RUN / "index.npz")
    calls = {"L0": lambda r: model_predict(r, index),
             "G1": lambda r: geometry_predict(r, G1_LIMITS)}
    for name in calls:
        for record in records[:2]: calls[name](record)
    rows = []
    for repeat in range(3):
        for i, record in enumerate(records):
            names = ("L0", "G1") if (repeat+i) % 2 == 0 else ("G1", "L0")
            for name in names:
                start = time.perf_counter()
                output = calls[name](record)
                rows.append(dict(frame_key=record["frame_key"], repeat=repeat,
                                 variant=name, elapsed_ms=1000*(time.perf_counter()-start),
                                 candidates=len(output["candidates"])))
    out = RUN / "timing12_pair"
    out.mkdir(parents=True, exist_ok=True)
    with (out / "measurements.jsonl").open("w", encoding="utf-8") as stream:
        for row in rows: stream.write(json.dumps(row)+"\n")
    summary = {}
    for name in calls:
        values = [row["elapsed_ms"] for row in rows if row["variant"] == name]
        summary[name] = dict(calls=len(values), p50_ms=float(np.percentile(values, 50)),
                             p95_ms=float(np.percentile(values, 95)),
                             over_100_ms=sum(x > 100 for x in values))
    summary["design"] = dict(frames=12, rounds=3, single_process=True,
                             alternating_order=True, gt_loaded=False,
                             opencv_threads=cv2.getNumThreads())
    (out / "summary.json").write_text(json.dumps(summary, indent=2)+"\n")
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
