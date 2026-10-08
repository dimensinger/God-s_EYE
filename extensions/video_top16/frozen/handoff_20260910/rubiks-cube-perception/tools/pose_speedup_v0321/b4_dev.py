"""One selected variant on known development64; reads stop at row64."""
import os
for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):os.environ[key]='1'
import argparse
from concurrent.futures import ProcessPoolExecutor
from collections import Counter
import cv2
import torch
from tools.pose_speedup_v031.phase00 import VALID
from tools.pose_speedup_v031.c0_proposal import ProposalIndex
from tools.pose_speedup_v031.phase01_eval import predict_traced
from tools.pose_speedup_v02.coverage_tolerance import compare
from .b2_train import judge_task
from .common import OLD,RUN,read,write,rows,digest

def main():
    parser=argparse.ArgumentParser();parser.add_argument('variant');args=parser.parse_args();name=args.variant
    torch.set_num_threads(1);cv2.setNumThreads(1)
    assert read(RUN/'B2/REVIEW.json')['result']=='PASS'
    checkpoint=read(RUN/'B2'/name/'selected.json')['checkpoint'];version=digest(checkpoint)
    out=RUN/'B4'/name/'dev64';observations=rows(VALID/'observations.jsonl',64);truths=rows(VALID/'hidden_gt.jsonl',64)
    assert observations==rows(OLD/'phase00/source_backup/validation256__observations.jsonl',64)
    assert truths==rows(OLD/'phase00/source_backup/validation256__hidden_gt.jsonl',64)
    write(out/'source.json',dict(observations=str(VALID/'observations.jsonl'),line_range=[0,64],frames=64,
        parent_source_backup_first64_content_equal=True,reference_source=read(OLD/'phase03/R_work_dev64/source.json'),
        checkpoint=str(checkpoint),checkpoint_digest=version,holdout192_read=False))
    index=ProposalIndex(checkpoint);tasks=[]
    for i,obs in enumerate(observations):
        path=out/'predictions'/f'{i:04d}.json'
        if path.exists():
            row=read(path);assert row['checkpoint_digest']==version
        else:
            pred,trace,stages=predict_traced(obs,index)
            row=dict(frame_index=i,frame_key=obs['frame_key'],variant=name,prediction=pred,candidate_trace=trace,
                stage_ms=stages,proposal_details=index.last_details,error=None,checkpoint_digest=version)
            write(path,row)
        if not (out/'judgments'/f'{i:04d}.json').exists():tasks.append((i,row,truths[i]))
    with ProcessPoolExecutor(max_workers=4) as pool:
        for i,result in pool.map(judge_task,tasks):write(out/'judgments'/f'{i:04d}.json',result)
    actual=[read(out/'judgments'/f'{i:04d}.json') for i in range(64)]
    parent=[read(OLD/'phase04/C1/judgments'/f'{i:04d}.json') for i in range(64)]
    relative=[]
    for i,row in enumerate(actual):
        reference=read(OLD/'phase03/R_work_dev64/judgments'/f'{i:04d}.json')
        assert row['frame_key']==reference['frame_key']==observations[i]['frame_key']
        new=dict(frame_key=row['frame_key'],candidates=row['candidate_judgments'])
        ok=not(reference['error'] or row['error'])
        relative.append(dict(frame_index=i,top16=compare(reference,new,execution_ok=ok),top1=compare(reference,new,top1=True,execution_ok=ok)))
    write(out/'summary.json',dict(frames=64,top16=sum(r['top16'] for r in actual),top1=sum(r['top1'] for r in actual),
        C1_top16=sum(r['top16'] for r in parent),C1_top1=sum(r['top1'] for r in parent),
        gained=[i for i in range(64) if actual[i]['top16'] and not parent[i]['top16']],
        lost=[i for i in range(64) if parent[i]['top16'] and not actual[i]['top16']],
        relative_R_work=relative,relative_top16_reasons=dict(Counter(r['top16']['reason'] for r in relative)),
        relative_top1_reasons=dict(Counter(r['top1']['reason'] for r in relative)),
        limitation='Known development data; this is not an independent holdout confirmation'))
    print('DEV64_DONE',name,sum(r['top16'] for r in actual))

if __name__=='__main__':main()
