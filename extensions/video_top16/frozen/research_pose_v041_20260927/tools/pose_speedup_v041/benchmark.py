"""Warm serial complete-entry timing on fixed frames 0..63 after quality runs."""
import json,time
import numpy as np
from .common import RUN,WORK,CONFIG,read,write
from . import coverage
from .refine import solve_starts

def main():
    lib=RUN/'P2/M0_d5_40'
    original_load=np.load
    loaded={str((lib/name).resolve()):original_load(lib/name,mmap_mode='r') for name in ('core.npy','xy.npy','mask.npy')}
    def preloaded(file,*args,**kwargs):
        key=str(__import__('pathlib').Path(file).resolve())
        return loaded[key] if key in loaded else original_load(file,*args,**kwargs)
    np.load=preloaded
    obs=[json.loads(x) for x in (WORK/'inputs/standard500/observations.jsonl').read_text(encoding='utf-8').splitlines()]
    old=WORK.parent/'research_pose_v04_20260926/artifacts/pose_speedup_v04/20260926_run001/P2/calibration_roi_v1/observations.jsonl'
    warm=[json.loads(x) for x in old.read_text(encoding='utf-8').splitlines()[:16]]
    cfg=read(CONFIG)
    for o in warm:
        starts,_=coverage.select_B(o,lib)
        solve_starts(o,starts,cfg)
    times=[];diff=[]
    for i in range(64):
        t=time.perf_counter();starts,info=coverage.select_B(obs[i],lib);pred=solve_starts(obs[i],starts,cfg)
        times.append((time.perf_counter()-t)*1000)
        oldpred=read(RUN/'P4/B_observation_only'/f'{i:04d}.json')['prediction']
        if [c['candidate_id'] for c in pred['candidates']] != [c['candidate_id'] for c in oldpred['candidates']]:diff.append(i)
        if (i+1)%8==0:print('SERIAL_BENCHMARK',i+1,64,flush=True)
    result=dict(frames=64,indices=list(range(64)),quality_result_different_frames=diff,
        model_library_mapping_preloaded=True,warmup_frames=16,warmup_source='v0.4 pressure calibration, disjoint from standard500',
        threads=1,measured='selection + pool rerank + up to16 starts refinement + output legality; excludes GT judge and file write',
        p50_ms=float(np.percentile(times,50)),p95_ms=float(np.percentile(times,95)),p99_ms=float(np.percentile(times,99)),max_ms=float(np.max(times)),
        time_ms=times)
    write(RUN/'P5/B_serial64_timing.json',result)
    print('SERIAL_BENCHMARK_COMPLETE',result['p50_ms'],result['p95_ms'],'quality_diff',len(diff),flush=True)
if __name__=='__main__':main()
