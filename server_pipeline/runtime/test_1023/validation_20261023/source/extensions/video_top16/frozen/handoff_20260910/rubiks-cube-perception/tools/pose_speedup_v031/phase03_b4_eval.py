"""B4 assignment-rerank quality on one fixed parent index and the same dev64."""
from __future__ import annotations
import argparse
from concurrent.futures import ProcessPoolExecutor,as_completed
import json
from tools.pose_speedup_v03.phase00 import lines
from .phase00 import RUN,VALID,digest
from .phase01 import write
from .phase01_eval import judge,predict_traced
from .b4_retrieval import B4Index

OUT=RUN/"phase03/B4"
INDEX=None

def init(parent,penalty):
    global INDEX
    INDEX=B4Index(RUN/"phase03"/parent/"index.npz",penalty)

def compute(task):
    i,record=task
    try:
        prediction,events,stage_ms=predict_traced(record,INDEX)
        return dict(frame_index=i,frame_key=record["frame_key"],variant="B4",
                    prediction=prediction,candidate_trace=events,stage_ms=stage_ms,
                    retrieval=INDEX.last_trace,error=None)
    except Exception as exc:
        return dict(frame_index=i,frame_key=record["frame_key"],variant="B4",
                    prediction=None,candidate_trace=[],stage_ms={},retrieval=INDEX.last_trace,
                    error=dict(type=type(exc).__name__,message=str(exc)))

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("stage",choices=("predict","judge"))
    parser.add_argument("--parent",choices=("B2","B3"),required=True)
    parser.add_argument("--workers",type=int,default=4)
    args=parser.parse_args()
    records=list(lines(VALID/"observations.jsonl"))[:64]
    penalty=json.loads((OUT/"unmatched_penalty.json").read_text())["value"]
    index_path=RUN/"phase03"/args.parent/"index.npz"
    contract=dict(parent=args.parent,parent_index=str(index_path),parent_index_digest=digest(index_path),
                  nearest_window=32,refinement_starts=4,unmatched_penalty=penalty,
                  development_or_holdout_used_to_set_penalty=False)
    if args.stage=="predict":
        if (OUT/"model.json").exists() and json.loads((OUT/"model.json").read_text())!=contract:
            raise RuntimeError("B4 parent/configuration was already fixed differently")
        write(OUT/"model.json",contract)
        with ProcessPoolExecutor(max_workers=args.workers,initializer=init,
                                 initargs=(args.parent,penalty)) as pool:
            futures={pool.submit(compute,(i,record)):i for i,record in enumerate(records)}
            for future in as_completed(futures):
                row=future.result();write(OUT/"predictions"/f"{row['frame_index']:04d}.json",row)
        return
    if json.loads((OUT/"model.json").read_text())["parent"]!=args.parent:
        raise RuntimeError("B4 parent mismatch")
    truths={x["frame_key"]:x for x in lines(VALID/"hidden_gt.jsonl")}
    tasks=[]
    for i,record in enumerate(records):
        row=json.loads((OUT/"predictions"/f"{i:04d}.json").read_text())
        if row["frame_key"]!=record["frame_key"]:raise RuntimeError("B4 prediction frame mismatch")
        tasks.append((i,row,truths[record["frame_key"]]))
    outcomes={}
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures={pool.submit(judge,(row,truth)):i for i,row,truth in tasks}
        for future in as_completed(futures):
            i=futures[future];value=future.result()
            write(OUT/"judgments"/f"{i:04d}.json",value)
            outcomes[value["frame_key"]]=value
    parent={json.loads((RUN/"phase03"/args.parent/"judgments"/f"{i:04d}.json").read_text())["frame_key"]:
            json.loads((RUN/"phase03"/args.parent/"judgments"/f"{i:04d}.json").read_text()) for i in range(64)}
    write(OUT/"paired_quality.json",dict(frames=64,parent=args.parent,
          parent_top16=sum(x["top16"] for x in parent.values()),B4_top16=sum(x["top16"] for x in outcomes.values()),
          parent_top1=sum(x["top1"] for x in parent.values()),B4_top1=sum(x["top1"] for x in outcomes.values()),
          gained=[k for k in parent if outcomes[k]["top16"] and not parent[k]["top16"]],
          lost=[k for k in parent if parent[k]["top16"] and not outcomes[k]["top16"]],
          errors=[k for k,x in outcomes.items() if x["error"]]))

if __name__=="__main__":main()
