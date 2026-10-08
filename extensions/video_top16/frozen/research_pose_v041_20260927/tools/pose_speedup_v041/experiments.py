"""Resumable standard500 A/B with fixed sources and one center."""
import argparse,hashlib,time
from concurrent.futures import ProcessPoolExecutor
from .common import CONFIG,RUN,WORK,read,write,require_review,status
from .coverage import select_A,select_B
from .refine import solve_starts
from tools.pose_speedup_v031.phase01_eval import judge

DATA=WORK/'inputs/standard500'
LIB=RUN/'P2/M0_d5_40'

def lines(path):
    import json
    return [json.loads(s) for s in path.read_text(encoding='utf-8').splitlines() if s.strip()]

def one(task):
    mode,i,observation,truth=task
    path=RUN/('P3/A_gt_near16_full' if mode=='A' else 'P4/B_observation_only')/f'{i:04d}.json'
    if path.exists():return read(path)
    started=time.perf_counter()
    starts,selection=select_A(observation,truth,LIB) if mode=='A' else select_B(observation,LIB)
    prediction=solve_starts(observation,starts,read(CONFIG))
    pose_ms=(time.perf_counter()-started)*1000
    row=dict(frame_index=i,frame_key=observation['frame_key'],variant=mode,prediction=prediction,error=None)
    judged=judge((row,truth))
    result=dict(**row,selection=selection,judgment=judged,starts=[s.tolist() for s in starts],pose_ms_parallel_diagnostic=pose_ms,
        truth_distance_norm=float(selection['true_distance']) if mode=='A' and 'true_distance' in selection else None)
    write(path,result)
    return result

def run(mode,count=500):
    require_review('P1');assert read(LIB/'manifest.json')['complete']
    assert mode in ('A','B') and 1<=count<=500
    directory=RUN/('P3/A_gt_near16_full' if mode=='A' else 'P4/B_observation_only');directory.mkdir(parents=True,exist_ok=True)
    obs=lines(DATA/'observations.jsonl');gt=lines(DATA/'hidden_gt.jsonl');assert len(obs)==len(gt)==500
    if mode=='B':
        # The selector accepts observation and library only; truth is passed to the offline judge after it returns.
        assert select_B.__code__.co_varnames[:2]==('observation','library')
    sources=['coverage.py','refine.py','geometry.py','axis_adapter.py','experiments.py']
    contract=dict(mode=mode,config=read(CONFIG),source_versions={f:hashlib.sha256((WORK/'tools/pose_speedup_v041'/f).read_bytes()).hexdigest() for f in sources},
        input_versions={f:hashlib.sha256((DATA/f).read_bytes()).hexdigest() for f in ['observations.jsonl','hidden_gt.jsonl']},
        library_count=read(LIB/'manifest.json')['count'],library_range=read(CONFIG)['distance_range'],center_count=1)
    if (directory/'contract.json').exists():assert read(directory/'contract.json')==contract,'Changed experiment contract'
    else:write(directory/'contract.json',contract)
    status('P3' if mode=='A' else 'P4','RUNNING',mode=mode,completed=sum((directory/f'{i:04d}.json').exists() for i in range(count)),total=count)
    records=[];started=time.perf_counter()
    with ProcessPoolExecutor(max_workers=4) as pool:
        for r in pool.map(one,[(mode,i,obs[i],gt[i]) for i in range(count)]):
            records.append(r)
            if len(records)%10==0:
                print('EXPERIMENT',mode,len(records),count,flush=True)
                status('P3' if mode=='A' else 'P4','RUNNING',mode=mode,completed=len(records),total=count)
    summary=dict(mode=mode,frames=count,top16=sum(r['judgment']['top16'] for r in records),top1=sum(r['judgment']['top1'] for r in records),
        empty=sum(not r['prediction']['candidates'] for r in records),elapsed_call_seconds=time.perf_counter()-started,
        labels='existing development set; A uses GT for starts only; B selector uses observation only; pose timing parallel diagnostic')
    write(directory/'summary.json',summary);status('P3' if mode=='A' else 'P4','COMPLETE',**summary)
    print('EXPERIMENT_COMPLETE',summary,flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['A','B']);p.add_argument('--count',type=int,default=500)
    a=p.parse_args();run(a.mode,a.count)
