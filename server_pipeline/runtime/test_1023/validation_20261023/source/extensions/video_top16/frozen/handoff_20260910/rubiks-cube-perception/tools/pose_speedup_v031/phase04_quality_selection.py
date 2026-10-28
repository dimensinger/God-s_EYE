"""Checkpoint selection from actual tune256 four-start pose outcomes."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor,as_completed
import json
import shutil
import time
import cv2
import numpy as np

from tools.pose_speedup_v03.phase00 import lines
from .phase00 import RUN,digest
from .phase01 import write
from .phase01_eval import predict_traced,judge
from .c0_proposal import ProposalIndex

TUNE=RUN/'phase03/tune256'
NAMES=('epoch_20','epoch_40','epoch_60','epoch_80','best_loss')


def paths(variant):
    root=RUN/'phase04'/variant
    return root,{name:(root/'best.pt' if name=='best_loss' else root/'checkpoints'/f'{name}.pt')
                 for name in NAMES}


def predict(variant):
    cv2.setNumThreads(1)
    root,checkpoints=paths(variant)
    observations=list(lines(TUNE/'observations.jsonl'))
    if len(observations)!=256:raise RuntimeError('Expected complete independent tune256')
    for name,path in checkpoints.items():
        if not path.is_file():raise FileNotFoundError(path)
        model=ProposalIndex(path)
        # Fixed warm-up does not use or score a query from the tune set.
        model.net.eval()
        folder=root/'quality_selection'/name
        for i,record in enumerate(observations):
            before=time.perf_counter()
            try:
                output,trace,stages=predict_traced(record,model)
                row=dict(frame_index=i,frame_key=record['frame_key'],variant=variant,prediction=output,
                         candidate_trace=trace,stage_ms=stages,
                         proposal_details=model.last_details,error=None)
            except Exception as exc:
                row=dict(frame_index=i,frame_key=record['frame_key'],variant=variant,prediction=None,
                         candidate_trace=[],stage_ms={},proposal_details={},
                         error=dict(type=type(exc).__name__,message=str(exc)))
            row['elapsed_ms']=1000*(time.perf_counter()-before)
            write(folder/'predictions'/f'{i:04d}.json',row)
        write(folder/'prediction_contract.json',dict(variant=variant,checkpoint=name,
              checkpoint_digest=digest(path),inputs=256,
              prediction_files=256,truth_loaded_during_prediction=False))


def judge_all(variant,workers):
    root,checkpoints=paths(variant)
    truth={row['frame_key']:row for row in lines(TUNE/'hidden_gt.jsonl')}
    for name in NAMES:
        folder=root/'quality_selection'/name
        rows=[json.loads((folder/'predictions'/f'{i:04d}.json').read_text()) for i in range(256)]
        for row in rows:
            row['variant']=variant
            if row['frame_key'] not in truth:raise RuntimeError('Tune key mismatch')
        judged=[None]*256
        with ProcessPoolExecutor(max_workers=workers) as pool:
            jobs={pool.submit(judge,(row,truth[row['frame_key']])):i for i,row in enumerate(rows)}
            for job in as_completed(jobs):
                i=jobs[job];judged[i]=job.result()
                write(folder/'judgments'/f'{i:04d}.json',judged[i])
        elapsed=np.asarray([row['elapsed_ms'] for row in rows])
        successes=[bool(row['top16']) for row in judged]
        summary=dict(variant=variant,checkpoint=name,frames=256,
            strict_top16=int(sum(successes)),strict_top1=int(sum(row['top1'] for row in judged)),
            timely_top16_100ms=int(sum(successes[i] and elapsed[i]<=100 for i in range(256))),
            p50_ms=float(np.percentile(elapsed,50)),p95_ms=float(np.percentile(elapsed,95)),
            exceptions=int(sum(bool(row['error']) for row in judged)),
            empty=int(sum(not row['prediction']['candidates'] if row['prediction'] else True for row in rows)),
            p3p_calls_max=max(row['proposal_details'].get('p3p_calls',0) for row in rows),
            refinement_starts_max=max(row['prediction']['work_counts']['refined_starts']
                                  for row in rows if row['prediction']))
        write(folder/'summary.json',summary)


def choose(variant):
    root,checkpoints=paths(variant)
    candidates=[]
    for name in NAMES:
        summary=json.loads((root/'quality_selection'/name/'summary.json').read_text())
        epoch=78 if name=='best_loss' else int(name.split('_')[-1])
        candidates.append(dict(name=name,epoch=epoch,**summary))
    ranked=sorted(candidates,key=lambda row:(-row['strict_top16'],-row['strict_top1'],
                   -row['timely_top16_100ms'],row['p95_ms'],row['epoch']))
    selected=ranked[0]
    shutil.copy2(checkpoints[selected['name']],root/'selected_by_quality.pt')
    write(root/'quality_selection/decision.json',dict(selection=selected,ranked=ranked,
          checkpoint_candidates=list(NAMES),selection_dataset='independent_tune256',
          dev64_used_for_selection=False,holdout192_read=False,
          protocol_caveat='Selection repair was preregistered only after initial loss-selected dev64 results were exposed; dev64 is not blind.'))


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('stage',choices=('predict','judge','choose'))
    parser.add_argument('--variant',choices=('C0','C1'),required=True)
    parser.add_argument('--workers',type=int,default=8)
    args=parser.parse_args()
    {'predict':predict,'judge':lambda v:judge_all(v,args.workers),'choose':choose}[args.stage](args.variant)

if __name__=='__main__':main()
