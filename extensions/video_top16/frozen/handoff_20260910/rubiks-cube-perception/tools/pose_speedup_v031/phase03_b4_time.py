"""Single-process paired parent/B4 pose timing with fixed model and exact outputs."""
import os
for name in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS"):
    os.environ[name]="1"
import argparse,json,time
import cv2
import numpy as np
from tools.pose_speedup_v03.l0_retrieval import Index
from tools.pose_speedup_v03.phase00 import lines
from .phase00 import RUN,VALID,digest
from .phase01 import write
from .phase01_eval import predict_traced
from .b4_retrieval import B4Index

OUT=RUN/"phase03/B4/timing12_pair"

def main():
    parser=argparse.ArgumentParser();parser.add_argument("--parent",choices=("B2","B3"),required=True);args=parser.parse_args()
    model=json.loads((RUN/"phase03/B4/model.json").read_text())
    if model["parent"]!=args.parent:raise RuntimeError("B4 parent changed")
    cv2.setNumThreads(1)
    records=list(lines(VALID/"observations.jsonl"))[:12]
    path=RUN/"phase03"/args.parent/"index.npz"
    before=time.perf_counter();base=Index(path);base_load=1000*(time.perf_counter()-before)
    before=time.perf_counter();b4=B4Index(path,model["unmatched_penalty"]);b4_load=1000*(time.perf_counter()-before)
    calls={args.parent:lambda r:predict_traced(r,base),"B4":lambda r:predict_traced(r,b4)}
    cold={}
    for name in calls:
        before=time.perf_counter();output,events,stages=calls[name](records[0])
        cold[name]=1000*(time.perf_counter()-before)
        write(OUT/"cold_outputs"/f"{name}.json",dict(frame_key=records[0]["frame_key"],
              prediction=output,candidate_trace=events,stage_ms=stages))
    for name in calls:
        for record in records[:2]:calls[name](record)
    rows=[]
    for repeat in range(3):
        for i,record in enumerate(records):
            names=(args.parent,"B4") if (repeat+i)%2==0 else ("B4",args.parent)
            for name in names:
                before=time.perf_counter();output,events,stages=calls[name](record)
                elapsed=1000*(time.perf_counter()-before)
                path=OUT/"outputs"/name/f"{repeat}_{i:04d}.json"
                write(path,dict(frame_key=record["frame_key"],prediction=output,
                                candidate_trace=events,stage_ms=stages))
                rows.append(dict(frame_key=record["frame_key"],variant=name,repeat=repeat,
                                 elapsed_ms=elapsed,stage_ms=stages,
                                 B4_retrieval=None if name!= "B4" else b4.last_trace,
                                 candidates=len(output["candidates"]),output_path=str(path),output_digest=digest(path)))
    write(OUT/"measurements.json",rows)
    summary={name:dict(calls=36,p50_ms=float(np.percentile([r["elapsed_ms"] for r in rows if r["variant"]==name],50)),
                       p95_ms=float(np.percentile([r["elapsed_ms"] for r in rows if r["variant"]==name],95)),
                       p99_ms=float(np.percentile([r["elapsed_ms"] for r in rows if r["variant"]==name],99)),
                       over_100_ms=sum(r["elapsed_ms"]>100 for r in rows if r["variant"]==name)) for name in calls}
    summary["design"]=dict(frames=12,rounds=3,alternating=True,single_process=True,
                           opencv_threads=cv2.getNumThreads(),library_threads={n:os.environ[n]
                           for n in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS")},
                           load_ms={args.parent:base_load,"B4":b4_load},cold_first_prediction_ms=cold,
                           GT_loaded=False,full_outputs_saved=True)
    write(OUT/"summary.json",summary)

if __name__=="__main__":main()
