"""Locked-parameter full-set evaluation, followed by a separate serial timing run."""
import argparse,os,time
from concurrent.futures import ProcessPoolExecutor,as_completed
import numpy as np
from .common import WORK,RUN,CONFIG,read,write
from .run_distance_ab100 import jsonl,sample_indices
from .refine import solve_starts
from .coverage import select_B
from tools.pose_mixed_joint.judge_cache import MemoJudge

BASE=WORK/'artifacts/pose_speedup_v041/20260927_f1920_pipeline'
OUT=BASE/'full500';DATA=WORK/'inputs/size_trial500_d5_20_57mm_f1920'
LIB=RUN/'P2/M0_d5_20'
INDEX=None
def init(mode):
    global INDEX
    if mode=='C1':
        from tools.pose_speedup_v031.c0_proposal import ProposalIndex
        INDEX=ProposalIndex(read(CONFIG)['C1_checkpoint'])

def judge_until_hit(prediction,truth):
    oracle=MemoJudge(truth);outcomes=[]
    for c in prediction['candidates'][:16]:
        row=oracle(dict(candidates=[c]))['candidates'][0];outcomes.append(row)
        if row['pass_all']:break
    return dict(frame_key=truth['frame_key'],top1=bool(outcomes and outcomes[0]['pass_all']),
        top16=any(r['pass_all'] for r in outcomes),candidates=len(prediction['candidates']),
        checked_candidates=len(outcomes),candidate_judgments=outcomes,
        evaluation_note='identical judge; stop after first success; failures fully evaluated')

def one(task):
    mode,i,o,g=task;path=OUT/mode/f'{i:04d}.json'
    if path.exists():return read(path)
    if mode=='B' and (BASE/'coarse_replay/B'/f'{i:04d}.json').exists():
        row=read(BASE/'coarse_replay/B'/f'{i:04d}.json');row['reused_fixed100']=True
        write(path,row);return row
    started=time.perf_counter()
    if mode=='B':
        starts,selection=select_B(o,LIB);prediction=solve_starts(o,starts,read(CONFIG))
    else:
        from tools.pose_speedup_v03.l0_solver import predict
        prediction=predict(o,INDEX);starts=[];selection={}
    elapsed=(time.perf_counter()-started)*1000
    row=dict(frame_index=i,frame_key=o['frame_key'],variant=mode,prediction=prediction,
        selection=selection,starts=[q.tolist() for q in starts],judgment=judge_until_hit(prediction,g),
        pose_ms_parallel_diagnostic=elapsed,reused_fixed100=False)
    write(path,row);return row

def summarize():
    summary={}
    for mode in ('B','C1'):
        rows=[read(p) for p in sorted((OUT/mode).glob('*.json'))]
        if rows:summary[mode]=dict(n=len(rows),top16=sum(r['judgment']['top16'] for r in rows),
            top1=sum(r['judgment']['top1'] for r in rows),empty=sum(not r['prediction']['candidates'] for r in rows),
            failures=[r['frame_index'] for r in rows if not r['judgment']['top16']])
    write(OUT/'summary.json',summary);print({k:(v['n'],v['top16']) for k,v in summary.items()},flush=True)

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--mode',choices=('B','C1'),required=True)
    parser.add_argument('--workers',type=int,default=8);args=parser.parse_args()
    assert read(CONFIG)['distance_range']==[5,20]
    subset=[read(BASE/'coarse_replay/B'/f'{i:04d}.json') for i in sample_indices()]
    assert sum(r['judgment']['top16'] for r in subset)>=75
    assert read(BASE/'coarse_replay/manifest.json')['configuration']==read(CONFIG)
    manifest=dict(configuration=read(CONFIG),dataset=str(DATA),library=str(LIB),workers=args.workers,
        timing_indices=sorted(np.random.default_rng(2026092709).choice(500,20,replace=False).tolist()),
        timing_note='20 preselected frames; separate warm serial measurement; no parallel elapsed-time claims')
    if (OUT/'manifest.json').exists():assert read(OUT/'manifest.json')==manifest
    write(OUT/'manifest.json',manifest)
    observations=jsonl(DATA/'observations.jsonl');gt=jsonl(DATA/'hidden_gt.jsonl')
    write(BASE/'STATUS.json',dict(phase='full500',mode=args.mode,state='running'))
    with ProcessPoolExecutor(max_workers=args.workers,initializer=init,initargs=(args.mode,)) as pool:
        pending=[pool.submit(one,(args.mode,i,o,g)) for i,(o,g) in enumerate(zip(observations,gt))]
        for n,future in enumerate(as_completed(pending),1):
            future.result()
            if n%25==0:print(args.mode,n,500,flush=True)
    summarize();write(BASE/'STATUS.json',dict(phase='full500',mode=args.mode,state='complete'))
if __name__=='__main__':main()
