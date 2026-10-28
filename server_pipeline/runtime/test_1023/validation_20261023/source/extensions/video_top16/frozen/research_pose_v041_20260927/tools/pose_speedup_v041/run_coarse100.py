"""Replay identical saved starts to isolate coarse-stage behavior."""
import os,time
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from .common import WORK,read,write
from .run_distance_ab100 import jsonl,sample_indices
from .refine import solve_starts
from tools.pose_speedup_v031.phase01_eval import judge

BASE=WORK/'artifacts/pose_speedup_v041/20260927_f1920_pipeline'
OUTPUT=BASE/os.environ.get('POSE_COARSE_RUN','coarse_replay')
CFG=WORK/'configs/pose_speedup_v041'/os.environ.get('POSE_COARSE_CONFIG','f1920_coarse.json')
def one(task):
    mode,index,observation,truth=task;out=OUTPUT/mode/f'{index:04d}.json'
    if out.exists():return read(out)
    saved=read(BASE/'new_library'/mode/f'{index:04d}.json')
    start=time.perf_counter()
    pred=solve_starts(observation,[np.asarray(q) for q in saved['starts']],read(CFG))
    elapsed=(time.perf_counter()-start)*1000
    row=dict(frame_index=index,frame_key=observation['frame_key'],variant=mode,prediction=pred,error=None)
    result=dict(**row,judgment=judge((row,truth)),starts=saved['starts'],selection=saved['selection'],
                pose_ms_parallel_diagnostic=elapsed,timing_note='refinement only; starts replayed, excludes retrieval')
    write(out,result);return result

def main():
    data=WORK/'inputs/size_trial500_d5_20_57mm_f1920'
    obs=jsonl(data/'observations.jsonl');gt=jsonl(data/'hidden_gt.jsonl');indices=sample_indices()
    manifest=dict(configuration=read(CFG),sample_indices=indices,source=str(BASE/'new_library'),
                  start_reuse='exact same16 as baseline; no new retrieval',workers=4)
    if (OUTPUT/'manifest.json').exists():assert read(OUTPUT/'manifest.json')==manifest
    write(OUTPUT/'manifest.json',manifest)
    for mode in ('B','A_proj'):
        write(BASE/'STATUS.json',dict(phase=OUTPUT.name,state='running',mode=mode))
        with ProcessPoolExecutor(max_workers=4) as pool:
            for n,row in enumerate(pool.map(one,[(mode,i,obs[i],gt[i]) for i in indices]),1):
                if n%10==0:print(mode,n,100,flush=True)
        print(mode,'hits',sum(read(OUTPUT/mode/f'{i:04d}.json')['judgment']['top16'] for i in indices),flush=True)
    write(BASE/'STATUS.json',dict(phase=OUTPUT.name,state='complete'))
if __name__=='__main__':main()
