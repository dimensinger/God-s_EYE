"""One same-input fixed R_work reference for the Phase 3 coverage comparisons."""
from __future__ import annotations
import os
for name in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS"):
    os.environ[name]="1"
from concurrent.futures import ProcessPoolExecutor,as_completed
import json
from tools.pose_speedup_v03.phase00 import lines
from tools.pose_speedup_v01.pipeline_variants import invoke
from tools.pose_mixed_joint.judge_cache import MemoJudge
from .phase00 import RUN,ROOT,VALID,digest
from .phase01 import write

OUT=RUN/"phase03/R_work_dev64"
FROZEN=ROOT/"artifacts/pose_speedup_v02/20260924_run001/finalization_20260925/frozen_c9.json"
CONFIG=None

def init(config):
    global CONFIG
    CONFIG=config

def worker(task):
    import cv2
    cv2.setNumThreads(1)
    i,record=task
    try:
        result=invoke(record,CONFIG,"R_work")
        return dict(frame_index=i,frame_key=record["frame_key"],result=result,error=None)
    except Exception as exc:
        return dict(frame_index=i,frame_key=record["frame_key"],result=None,
                    error=dict(type=type(exc).__name__,message=str(exc)))

def judge(task):
    row,truth=task
    if row["result"] is None:
        return dict(frame_index=row["frame_index"],frame_key=row["frame_key"],error=row["error"],candidates=[])
    oracle=MemoJudge(truth)
    candidates=[oracle(dict(candidates=[c]))["candidates"][0]
                for c in row["result"]["prediction"]["candidates"]]
    return dict(frame_index=row["frame_index"],frame_key=row["frame_key"],candidates=candidates,
                top16=any(c["pass_all"] for c in candidates),
                top1=bool(candidates and candidates[0]["pass_all"]),error=None)

def main():
    import argparse
    parser=argparse.ArgumentParser();parser.add_argument("stage",choices=("predict","judge"));args=parser.parse_args()
    config=json.loads(FROZEN.read_text())["legacy_config"]
    records=list(lines(VALID/"observations.jsonl"))[:64]
    if args.stage=="predict":
        write(OUT/"source.json",dict(frozen_path=str(FROZEN),frozen_digest=digest(FROZEN),
              validation_observation_digest=digest(VALID/"observations.jsonl"),
              reference="R_work",frames=64,holdout_accessed=False))
        with ProcessPoolExecutor(max_workers=2,initializer=init,initargs=(config,)) as pool:
            futures={pool.submit(worker,(i,record)):i for i,record in enumerate(records)}
            for future in as_completed(futures):
                row=future.result();write(OUT/"predictions"/f"{row['frame_index']:04d}.json",row)
        return
    truths={x["frame_key"]:x for x in lines(VALID/"hidden_gt.jsonl")}
    tasks=[]
    for i,record in enumerate(records):
        row=json.loads((OUT/"predictions"/f"{i:04d}.json").read_text())
        if row["frame_key"]!=record["frame_key"]:raise RuntimeError("Reference frame mismatch")
        tasks.append((row,truths[record["frame_key"]]))
    with ProcessPoolExecutor(max_workers=4) as pool:
        futures={pool.submit(judge,task):task[0]["frame_index"] for task in tasks}
        for future in as_completed(futures):
            result=future.result();write(OUT/"judgments"/f"{result['frame_index']:04d}.json",result)
    rows=[json.loads((OUT/"judgments"/f"{i:04d}.json").read_text()) for i in range(64)]
    write(OUT/"summary.json",dict(frames=64,top16=sum(x.get("top16",False) for x in rows),
          top1=sum(x.get("top1",False) for x in rows),errors=[x["frame_key"] for x in rows if x["error"]]))

if __name__=="__main__":main()
