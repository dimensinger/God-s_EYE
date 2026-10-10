"""Same-input B2 quality with four L0 refinement starts."""
from __future__ import annotations
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json

from tools.pose_speedup_v03.l0_retrieval import Index
from tools.pose_speedup_v03.phase00 import lines
from .phase00 import VALID, RUN
from .phase01 import OUT as A0, write
from .phase01_eval import judge, predict_traced

OUT = RUN / "phase03/B2"
INDEX = None
VARIANT = "B2"


def init(index_path, variant):
    global INDEX, VARIANT
    INDEX = Index(index_path)
    VARIANT = variant


def compute(task):
    i, record = task
    try:
        proposals = INDEX.propose(record, top=4)
        prediction, trace, stage_ms = predict_traced(record, INDEX)
        return dict(frame_index=i,frame_key=record["frame_key"],variant=VARIANT,
                    proposals=proposals,prediction=prediction,candidate_trace=trace,
                    stage_ms=stage_ms,error=None)
    except Exception as exc:
        return dict(frame_index=i,frame_key=record["frame_key"],variant=VARIANT,
                    proposals=[],prediction=None,candidate_trace=[],stage_ms={},
                    error=dict(type=type(exc).__name__,message=str(exc)))


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("stage",choices=("predict","judge"))
    parser.add_argument("--variant",choices=("B2","B3"),default="B2")
    parser.add_argument("--workers",type=int,default=4)
    args=parser.parse_args()
    global OUT
    OUT=RUN/"phase03"/args.variant
    observations=list(lines(VALID/"observations.jsonl"))[:64]
    if args.stage=="predict":
        with ProcessPoolExecutor(max_workers=args.workers,initializer=init,
                                 initargs=(OUT/"index.npz",args.variant)) as pool:
            futures={pool.submit(compute,(i,r)):i for i,r in enumerate(observations)}
            for future in as_completed(futures):
                row=future.result()
                write(OUT/"predictions"/f"{row['frame_index']:04d}.json",row)
        return
    truths={x["frame_key"]:x for x in lines(VALID/"hidden_gt.jsonl")}
    tasks=[]
    for i,record in enumerate(observations):
        row=json.loads((OUT/"predictions"/f"{i:04d}.json").read_text())
        if row["frame_key"]!=record["frame_key"]:raise RuntimeError("Input/output mismatch")
        tasks.append((i,row,truths[record["frame_key"]]))
    results={}
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures={pool.submit(judge,(row,truth)):i for i,row,truth in tasks}
        for future in as_completed(futures):
            i=futures[future]
            row=future.result()
            write(OUT/"judgments"/f"{i:04d}.json",row)
            results[row["frame_key"]]=row
    a0={json.loads((A0/"judgments/A0"/f"{i:04d}.json").read_text())["frame_key"]:
        json.loads((A0/"judgments/A0"/f"{i:04d}.json").read_text()) for i in range(64)}
    write(OUT/"paired_quality.json",dict(frames=64,A0_top16=sum(x["top16"] for x in a0.values()),
          variant=args.variant, variant_top16=sum(x["top16"] for x in results.values()),
          A0_top1=sum(x["top1"] for x in a0.values()),variant_top1=sum(x["top1"] for x in results.values()),
          gained=[k for k in a0 if results[k]["top16"] and not a0[k]["top16"]],
          lost=[k for k in a0 if a0[k]["top16"] and not results[k]["top16"]],
          errors=[k for k,x in results.items() if x["error"]],
          average_candidates=sum(x["candidates"] for x in results.values())/64))


if __name__=="__main__":main()
