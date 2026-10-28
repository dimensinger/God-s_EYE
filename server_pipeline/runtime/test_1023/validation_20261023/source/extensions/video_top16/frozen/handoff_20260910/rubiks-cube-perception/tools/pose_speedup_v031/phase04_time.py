"""Clean paired B3/C0 time with full output identity for each call."""
import os
for name in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[name]='1'
import time
import argparse
import cv2
import numpy as np
from tools.pose_speedup_v03.l0_retrieval import Index
from tools.pose_speedup_v03.phase00 import lines
from .phase00 import VALID,RUN,digest
from .phase01 import write
from .phase01_eval import predict_traced
from .c0_proposal import ProposalIndex

OUT=RUN/'phase04/C0/timing12_pair'


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--variant',choices=('C0','C1'),default='C0')
    args=parser.parse_args()
    variant=args.variant
    global OUT
    OUT=RUN/'phase04'/variant/'timing12_pair'
    cv2.setNumThreads(1)
    records=list(lines(VALID/'observations.jsonl'))[:12]
    before=time.perf_counter();b3=Index(RUN/'phase03/B3/index.npz');b3_load=1000*(time.perf_counter()-before)
    folder=RUN/'phase04'/variant
    selected=folder/'selected_by_quality.pt'
    before=time.perf_counter();c0=ProposalIndex(selected if selected.is_file() else folder/'best.pt');c0_load=1000*(time.perf_counter()-before)
    algorithms={'B3':b3,variant:c0}
    cold={}
    for name,index in algorithms.items():
        before=time.perf_counter();result,events,stages=predict_traced(records[0],index)
        cold[name]=1000*(time.perf_counter()-before)
        write(OUT/'cold_outputs'/f'{name}.json',dict(frame_key=records[0]['frame_key'],
              prediction=result,candidate_trace=events,stage_ms=stages))
    for index in algorithms.values():
        for row in records[:2]:predict_traced(row,index)
    rows=[]
    for repeat in range(3):
        for i,record in enumerate(records):
            order=('B3',variant) if (repeat+i)%2==0 else (variant,'B3')
            for name in order:
                before=time.perf_counter();result,events,stages=predict_traced(record,algorithms[name])
                elapsed=1000*(time.perf_counter()-before)
                path=OUT/'outputs'/name/f'{repeat}_{i:04d}.json'
                write(path,dict(frame_key=record['frame_key'],prediction=result,
                                candidate_trace=events,stage_ms=stages,
                                proposal_details=c0.last_details if name==variant else None))
                rows.append(dict(frame_key=record['frame_key'],variant=name,repeat=repeat,
                                 elapsed_ms=elapsed,candidates=len(result['candidates']),
                                 stage_ms=stages,output_path=str(path),output_digest=digest(path)))
    write(OUT/'measurements.json',rows)
    summary={name:dict(calls=36,p50_ms=float(np.percentile([x['elapsed_ms'] for x in rows if x['variant']==name],50)),
                       p95_ms=float(np.percentile([x['elapsed_ms'] for x in rows if x['variant']==name],95)),
                       p99_ms=float(np.percentile([x['elapsed_ms'] for x in rows if x['variant']==name],99)),
                       max_ms=max(x['elapsed_ms'] for x in rows if x['variant']==name),
                       over_100_ms=sum(x['elapsed_ms']>100 for x in rows if x['variant']==name)) for name in algorithms}
    summary['design']=dict(frames=12,rounds=3,single_process=True,alternating=True,
        opencv_threads=cv2.getNumThreads(),library_threads={n:os.environ[n] for n in
        ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS')},
        load_ms={'B3':b3_load,variant:c0_load},cold_first_prediction_ms=cold,
        GT_loaded=False,full_outputs_saved=True)
    write(OUT/'summary.json',summary)

if __name__=='__main__':main()
