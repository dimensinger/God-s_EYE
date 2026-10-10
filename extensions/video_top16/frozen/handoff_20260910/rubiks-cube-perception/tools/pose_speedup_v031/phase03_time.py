"""Paired A0/B2 warm timing and exact output binding."""
import os
for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[name]="1"
import time
import argparse
import cv2
import numpy as np
from tools.pose_speedup_v03.l0_retrieval import Index
from tools.pose_speedup_v03.phase00 import lines
from .phase00 import VALID, RUN, digest
from .phase01 import OUT as A0, write
from .phase01_eval import predict_traced

OUT=RUN/"phase03/B2/timing12_pair"

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--variant",choices=("B2","B3"),default="B2")
    args=parser.parse_args()
    variant=args.variant
    out=RUN/"phase03"/variant/"timing12_pair"
    cv2.setNumThreads(1)
    records=list(lines(VALID/"observations.jsonl"))[:12]
    before=time.perf_counter();a0=Index(A0/"index.npz");a0_load=1000*(time.perf_counter()-before)
    before=time.perf_counter();expanded=Index(RUN/"phase03"/variant/"index.npz");expanded_load=1000*(time.perf_counter()-before)
    calls={"A0":lambda r:predict_traced(r,a0),variant:lambda r:predict_traced(r,expanded)}
    cold={}
    for name in calls:
        before=time.perf_counter();result,events,stages=calls[name](records[0])
        cold[name]=1000*(time.perf_counter()-before)
        write(out/"cold_outputs"/f"{name}.json",dict(frame_key=records[0]["frame_key"],
              prediction=result,candidate_trace=events,stage_ms=stages))
    for name in calls:
        for record in records[:2]:calls[name](record)
    rows=[]
    for repeat in range(3):
        for i,record in enumerate(records):
            order=("A0",variant) if (repeat+i)%2==0 else (variant,"A0")
            for name in order:
                before=time.perf_counter();result,events,stages=calls[name](record)
                elapsed=1000*(time.perf_counter()-before)
                path=out/"outputs"/name/f"{repeat}_{i:04d}.json"
                write(path,dict(frame_key=record["frame_key"],prediction=result,
                                candidate_trace=events,stage_ms=stages))
                rows.append(dict(frame_key=record["frame_key"],variant=name,repeat=repeat,
                                 elapsed_ms=elapsed,candidates=len(result["candidates"]),
                                 stage_ms=stages,output_path=str(path),output_digest=digest(path)))
    write(out/"measurements.json",rows)
    summary={name:dict(calls=36,p50_ms=float(np.percentile([x["elapsed_ms"] for x in rows if x["variant"]==name],50)),
                       p95_ms=float(np.percentile([x["elapsed_ms"] for x in rows if x["variant"]==name],95)),
                       p99_ms=float(np.percentile([x["elapsed_ms"] for x in rows if x["variant"]==name],99)),
                       max_ms=max(x["elapsed_ms"] for x in rows if x["variant"]==name),
                       over_100_ms=sum(x["elapsed_ms"]>100 for x in rows if x["variant"]==name)) for name in calls}
    summary["design"]=dict(frames=12,rounds=3,single_process=True,alternating=True,
                           opencv_threads=cv2.getNumThreads(),library_threads={n:os.environ[n]
                           for n in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS")},
                           load_ms={"A0":a0_load,variant:expanded_load},cold_first_prediction_ms=cold,
                           GT_loaded=False,full_outputs_saved=True,index_memory_bytes={
                               "A0":sum(a0.__dict__[n].nbytes for n in ("features","states","boxes","cameras","keys")),
                               variant:sum(expanded.__dict__[n].nbytes for n in ("features","states","boxes","cameras","keys"))})
    write(out/"summary.json",summary)

if __name__=="__main__":main()
