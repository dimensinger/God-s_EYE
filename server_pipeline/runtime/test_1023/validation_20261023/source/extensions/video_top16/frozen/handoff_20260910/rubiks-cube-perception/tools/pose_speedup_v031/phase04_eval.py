"""One frozen C0 dev64 evaluation, paired with the selected B3 retrieval version."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor,as_completed
import json

from tools.pose_speedup_v03.phase00 import lines
from .phase00 import RUN,VALID
from .phase01 import write
from .phase01_eval import predict_traced,judge
from .c0_proposal import ProposalIndex

OUT=RUN/'phase04/C0'
INDEX=None
VARIANT='C0'


def init(out,variant):
    global INDEX
    global VARIANT
    VARIANT=variant
    selected=out/'selected_by_quality.pt'
    INDEX=ProposalIndex(selected if selected.is_file() else out/'best.pt')


def compute(item):
    i,record=item
    try:
        prediction,trace,stages=predict_traced(record,INDEX)
        return dict(frame_index=i,frame_key=record['frame_key'],variant=VARIANT,
                    prediction=prediction,candidate_trace=trace,stage_ms=stages,
                    proposal_details=INDEX.last_details,error=None)
    except Exception as exc:
        return dict(frame_index=i,frame_key=record['frame_key'],variant=VARIANT,
                    prediction=None,candidate_trace=[],stage_ms={},proposal_details={},
                    error=dict(type=type(exc).__name__,message=str(exc)))


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('stage',choices=('predict','judge'))
    parser.add_argument('--workers',type=int,default=4)
    parser.add_argument('--variant',choices=('C0','C1'),default='C0')
    args=parser.parse_args()
    global OUT,VARIANT
    VARIANT=args.variant
    OUT=RUN/'phase04'/args.variant
    observations=list(lines(VALID/'observations.jsonl'))[:64]
    if args.stage=='predict':
        with ProcessPoolExecutor(max_workers=args.workers,initializer=init,
                                 initargs=(OUT,args.variant)) as pool:
            futures={pool.submit(compute,(i,row)):i for i,row in enumerate(observations)}
            for future in as_completed(futures):
                result=future.result()
                write(OUT/'predictions'/f'{result["frame_index"]:04d}.json',result)
        return
    truths={row['frame_key']:row for row in lines(VALID/'hidden_gt.jsonl')}
    tasks=[]
    for i,observation in enumerate(observations):
        result=json.loads((OUT/'predictions'/f'{i:04d}.json').read_text())
        if result['frame_key']!=observation['frame_key']:
            raise RuntimeError('Prediction/observation mismatch')
        tasks.append((i,result,truths[observation['frame_key']]))
    judged={}
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures={pool.submit(judge,(prediction,truth)):i for i,prediction,truth in tasks}
        for future in as_completed(futures):
            result=future.result();i=futures[future]
            write(OUT/'judgments'/f'{i:04d}.json',result)
            judged[result['frame_key']]=result
    parent_dir=RUN/'phase03/B3/judgments'
    parent={json.loads((parent_dir/f'{i:04d}.json').read_text())['frame_key']:
            json.loads((parent_dir/f'{i:04d}.json').read_text()) for i in range(64)}
    write(OUT/'paired_quality.json',dict(frames=64,parent='B3',variant=args.variant,
          B3_top16=sum(x['top16'] for x in parent.values()),
          variant_top16=sum(x['top16'] for x in judged.values()),
          B3_top1=sum(x['top1'] for x in parent.values()),
          variant_top1=sum(x['top1'] for x in judged.values()),
          gained=[k for k in parent if judged[k]['top16'] and not parent[k]['top16']],
          lost=[k for k in parent if parent[k]['top16'] and not judged[k]['top16']],
          errors=[k for k,x in judged.items() if x['error']],
          p3p_calls_max=max(json.loads((OUT/'predictions'/f'{i:04d}.json').read_text())['proposal_details'].get('p3p_calls',0) for i in range(64)),
          refinement_starts_max=max(json.loads((OUT/'predictions'/f'{i:04d}.json').read_text())['prediction']['work_counts']['refined_starts'] for i in range(64) if json.loads((OUT/'predictions'/f'{i:04d}.json').read_text())['prediction'])))

if __name__=='__main__':main()
