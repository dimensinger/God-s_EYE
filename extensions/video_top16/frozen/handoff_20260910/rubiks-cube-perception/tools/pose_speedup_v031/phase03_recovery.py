"""Same sixteen preselected inputs: top-four isolated recovery at each library size."""
from __future__ import annotations
import argparse
from concurrent.futures import ProcessPoolExecutor,as_completed
import json
from tools.pose_speedup_v03.l0_retrieval import Index
from tools.pose_speedup_v03.phase00 import lines
from tools.pose_mixed_joint.judge_cache import MemoJudge
from .phase00 import RUN,VALID
from .phase01 import write
from .phase01_eval import predict_traced
from .phase02_diag import FixedOne,candidate

INDEX=None

def init(path):
    global INDEX
    INDEX=Index(path)

def worker(task):
    i,record,truth=task
    oracle=MemoJudge(truth)
    proposals=INDEX.propose(record,top=4)
    rows=[]
    for p in proposals:
        initial=oracle(dict(candidates=[candidate(p)]))["candidates"][0]
        prediction,events,stages=predict_traced(record,FixedOne(p))
        judged=[oracle(dict(candidates=[x]))["candidates"][0] for x in prediction["candidates"]]
        rows.append(dict(source_key=p["source_key"],retrieval_rank=p["rank"],
                         initial_strict=initial["pass_all"],
                         isolated_final_strict=any(x["pass_all"] for x in judged),
                         returned_candidates=len(judged)))
    return dict(frame_index=i,frame_key=record["frame_key"],
                top4_recoverable=any(x["isolated_final_strict"] for x in rows),proposals=rows)

def main():
    parser=argparse.ArgumentParser();parser.add_argument("--variant",choices=("B2","B3"),required=True);args=parser.parse_args()
    out=RUN/"phase03"/args.variant
    chosen=json.loads((RUN/"phase02/diagnostic_selection.json").read_text())["indices"]
    obs=list(lines(VALID/"observations.jsonl"))[:64]
    truth={x["frame_key"]:x for x in lines(VALID/"hidden_gt.jsonl")}
    tasks=[(i,obs[i],truth[obs[i]["frame_key"]]) for i in chosen]
    with ProcessPoolExecutor(max_workers=4,initializer=init,initargs=(out/"index.npz",)) as pool:
        futures={pool.submit(worker,task):task[0] for task in tasks}
        for future in as_completed(futures):
            row=future.result();write(out/"isolated_top4"/f"{row['frame_index']:04d}.json",row)
    rows=[json.loads((out/"isolated_top4"/f"{i:04d}.json").read_text()) for i in chosen]
    write(out/"isolated_top4_summary.json",dict(frames=len(rows),
          recoverable=sum(x["top4_recoverable"] for x in rows),
          initial_strict_frames=sum(any(p["initial_strict"] for p in x["proposals"]) for x in rows),
          only_fixed_diagnostic_subset=True,not_online_extra_work=True))

if __name__=="__main__":main()
