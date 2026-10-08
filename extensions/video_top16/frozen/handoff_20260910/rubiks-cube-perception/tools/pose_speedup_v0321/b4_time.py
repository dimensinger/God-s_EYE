"""Original twelve development inputs, three alternating rounds, output-bound judging."""
import os
for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):os.environ[key]='1'
import time
import json
import argparse
import cv2
import numpy as np
import torch
from tools.pose_speedup_v031.phase00 import VALID
from tools.pose_speedup_v031.phase01_eval import predict_traced,judge
from tools.pose_speedup_v031.c0_proposal import ProposalIndex
from .select_triple import SelectTripleProposal
from .common import OLD,RUN,CHECKPOINT,read,write,rows,digest,signature

def main():
    parser=argparse.ArgumentParser();parser.add_argument('variant');args=parser.parse_args();name=args.variant
    cv2.setNumThreads(1);torch.set_num_threads(1)
    observations=rows(VALID/'observations.jsonl',12)
    archived=rows(OLD/'phase00/source_backup/validation256__observations.jsonl',12)
    assert observations==archived,'Original timing input content changed'
    old_measurements=read(OLD/'phase04/C1/timing12_pair/measurements.json')
    old_keys=[r['frame_key'] for r in old_measurements if r['variant']=='C1' and r['repeat']==0]
    assert old_keys==[r['frame_key'] for r in observations]
    if name=='LA_SELECT_T':checkpoint=CHECKPOINT;constructor=SelectTripleProposal
    else:checkpoint=read(RUN/'B2'/name/'selected.json')['checkpoint'];constructor=ProposalIndex
    out=RUN/'B4'/name/'timing12';out.mkdir(parents=True,exist_ok=True)
    if (out/'summary.json').exists():raise RuntimeError('Timing already complete; do not repeat without new evidence')
    start=time.perf_counter();parent=ProposalIndex(CHECKPOINT);parent_load=(time.perf_counter()-start)*1000
    start=time.perf_counter();candidate=constructor(checkpoint);candidate_load=(time.perf_counter()-start)*1000
    algorithms={'C1':parent,name:candidate};cold={}
    for label,index in algorithms.items():
        start=time.perf_counter();prediction,trace,stages=predict_traced(observations[0],index);cold[label]=(time.perf_counter()-start)*1000
        write(out/'cold'/f'{label}.json',dict(prediction=prediction,candidate_trace=trace,stage_ms=stages))
        for obs in observations[:2]:predict_traced(obs,index)
    measurements=[]
    for repeat in range(3):
        for i,obs in enumerate(observations):
            for label in (('C1',name) if (repeat+i)%2==0 else (name,'C1')):
                start=time.perf_counter();pred,trace,stages=predict_traced(obs,algorithms[label]);elapsed=(time.perf_counter()-start)*1000
                path=out/'outputs'/label/f'{repeat}_{i:04d}.json'
                write(path,dict(frame_index=i,frame_key=obs['frame_key'],variant=label,prediction=pred,error=None,
                    candidate_trace=trace,stage_ms=stages,proposal_details=algorithms[label].last_details))
                measurements.append(dict(frame_index=i,frame_key=obs['frame_key'],repeat=repeat,variant=label,
                    elapsed_ms=elapsed,output_path=str(path),output_digest=digest(path)))
    write(out/'measurements.json',measurements)
    # GT is opened after the entire timing pass and limited at the file-reading stage.
    truths=rows(VALID/'hidden_gt.jsonl',12);judged={};summary={}
    for item in measurements:
        assert digest(item['output_path'])==item['output_digest']
        row=read(item['output_path']);key=(item['variant'],item['frame_index'],json.dumps(signature(row['prediction']),sort_keys=True))
        if key not in judged:judged[key]=judge((row,truths[item['frame_index']]))
        item['strict_top16']=judged[key]['top16'];item['strict_top1']=judged[key]['top1']
        write(out/'judgments'/item['variant']/f"{item['repeat']}_{item['frame_index']:04d}.json",judged[key])
    for label in algorithms:
        selected=[r for r in measurements if r['variant']==label];elapsed=[r['elapsed_ms'] for r in selected]
        perframe=[]
        for i in range(12):
            frame=[r for r in selected if r['frame_index']==i]
            perframe.append(dict(frame_index=i,strict_call_fraction=sum(r['strict_top16'] for r in frame)/3,
                H16_60=sum(r['strict_top16'] and r['elapsed_ms']<=60 for r in frame)/3,
                H16_100=sum(r['strict_top16'] and r['elapsed_ms']<=100 for r in frame)/3,
                H1_60=sum(r['strict_top1'] and r['elapsed_ms']<=60 for r in frame)/3,
                H1_100=sum(r['strict_top1'] and r['elapsed_ms']<=100 for r in frame)/3))
        summary[label]=dict(p50_ms=float(np.percentile(elapsed,50)),p95_ms=float(np.percentile(elapsed,95)),
            p99_ms=float(np.percentile(elapsed,99)),max_ms=max(elapsed),over100=sum(t>100 for t in elapsed),
            per_frame=perframe,H16_60=float(np.mean([r['H16_60'] for r in perframe])),H16_100=float(np.mean([r['H16_100'] for r in perframe])),
            calls=36,distinct_frames=12,over100_fraction=sum(t>100 for t in elapsed)/36,
            empty_calls=sum(not read(r['output_path'])['prediction']['candidates'] for r in selected),
            H1_60=float(np.mean([r['H1_60'] for r in perframe])),H1_100=float(np.mean([r['H1_100'] for r in perframe])))
    write(out/'summary.json',dict(variants=summary,load_ms={'C1':parent_load,name:candidate_load},cold_ms=cold,
        timing_scope='T_pose only; original12 x3; one thread; no concurrent training/judging',
        input_source=str(VALID/'observations.jsonl'),source_line_indices=list(range(12)),
        original_source_backup_first12_content_equal=True,
        no_holdout_rows_read=True,complete_output_bound_judgments=True))
    write(out/'judged_measurements.json',measurements)
    print('TIMING_DONE',name)

if __name__=='__main__':main()
