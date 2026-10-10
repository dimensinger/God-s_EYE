"""Inspect whether B4's fixed nearest-32 window contains recoverable starts."""
import argparse
from concurrent.futures import ProcessPoolExecutor,as_completed
import json
from tools.pose_speedup_v03.l0_retrieval import Index
from tools.pose_speedup_v03.phase00 import lines
from .phase00 import RUN,VALID
from .phase01 import write
from . import phase02_diag

def init(path):
    phase02_diag.INDEX=Index(path)
    phase02_diag.INDEX.row_for_key={str(key):i for i,key in enumerate(phase02_diag.INDEX.keys)}

def main():
    parser=argparse.ArgumentParser();parser.add_argument("--variant",choices=("B2","B3"),required=True);args=parser.parse_args()
    out=RUN/"phase03"/args.variant
    chosen=json.loads((RUN/"phase02/diagnostic_selection.json").read_text())["indices"]
    obs=list(lines(VALID/"observations.jsonl"))[:64]
    truths={x["frame_key"]:x for x in lines(VALID/"hidden_gt.jsonl")}
    tasks=[(i,obs[i],truths[obs[i]["frame_key"]]) for i in chosen]
    with ProcessPoolExecutor(max_workers=4,initializer=init,initargs=(out/"index.npz",)) as pool:
        futures={pool.submit(phase02_diag.diagnose,task):task[0] for task in tasks}
        for future in as_completed(futures):
            row=future.result();write(out/"window32"/f"{row['frame_index']:04d}.json",row)
    rows=[json.loads((out/"window32"/f"{i:04d}.json").read_text()) for i in chosen]
    write(out/"window32_summary.json",dict(frames=16,top32_recoverable=sum(x["top32_recoverable"] for x in rows),
          top4_recoverable=sum(x["top4_recoverable"] for x in rows),
          recoverable_only_outside_first32="unknown_without_larger_offline_exhaustive_search",
          total_inspected=sum(x["inspected"] for x in rows),offline_only=True))

if __name__=="__main__":main()
