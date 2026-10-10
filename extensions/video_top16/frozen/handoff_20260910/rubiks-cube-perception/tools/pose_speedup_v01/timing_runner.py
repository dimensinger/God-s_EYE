"""S1 clean single-process timing; baseline callbacks perform real computation."""
import os
for name in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[name] = '1'
import argparse
import hashlib
import json
import platform
import subprocess
import sys
import time
from pathlib import Path
import cv2
import numpy as np
import scipy
from .common import ROOT, HISTORY, RUN, load, dump, status
from .stable_reference import solve_frame
from tools.a192_pose_iou_validation.candidate_visibility import _cached
from tools.a192_pose_iou_validation.d4_adapter import _modules
from tools.top64_uniform_error.solver import solve_observation

def group(o):
    nv, nc = len(o['vertices_xy']), len(o['centers_xy'])
    return 'no_center' if nc==0 else 'mixed' if nv<4 else 'legacy_low' if nv<6 else 'legacy_high'

def choose(records):
    rng = np.random.default_rng(202609240071); chosen = []
    for name in ('no_center','mixed','legacy_low','legacy_high'):
        options = [i for i,o in enumerate(records) if group(o)==name]
        chosen.extend(int(i) for i in rng.choice(options,min(3,len(options)),replace=False))
    rest = [i for i in range(len(records)) if i not in chosen]
    chosen.extend(int(i) for i in rng.choice(rest,12-len(chosen),replace=False))
    return [records[i] for i in chosen]

def invoke(record,cfg):
    baseline_details = []
    def actual_baseline(sub,config):
        result = solve_observation(sub,config)
        baseline_details.append(dict(timings=result.get('timings',{}),
            work=result.get('work_counts',{}), generation=result.get('generation',{})))
        return result
    _cached.cache_clear()
    started = time.perf_counter()
    prediction = solve_frame(record,cfg,baseline_call=actual_baseline)
    elapsed = 1000.*(time.perf_counter()-started)
    return dict(elapsed_ms=elapsed,prediction=prediction,actual_baseline_calls=len(baseline_details),
                baseline_details=baseline_details,visibility_cache=_cached.cache_info()._asdict())

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--rounds',type=int,choices=[3,5],default=3)
    args=parser.parse_args()
    stable=json.loads((RUN/'s0/stable_reference.json').read_text())
    for source,digest in stable['source_versions'].items():
        assert hashlib.sha256(Path(source).read_bytes()).hexdigest()==digest, source
    out=RUN/'s1/reference12_v1';out.mkdir(parents=True,exist_ok=True)
    records=choose(load(HISTORY/'p1/A11/observations.jsonl'))
    cfg=stable['legacy_config']; cv2.setNumThreads(1)
    cpu=subprocess.run(['powershell.exe','-NoProfile','-Command',
        '(Get-CimInstance Win32_Processor).Name'],capture_output=True,text=True,errors='replace').stdout.strip()
    manifest=dict(frames=[r['frame_key'] for r in records], groups=[group(r) for r in records],
        seed=202609240071, rounds=args.rounds, python=sys.version, executable=sys.executable,
        numpy=np.__version__, scipy=scipy.__version__, opencv=cv2.__version__, cpu=cpu,
        math_threads=1, cached_baseline=False, gt_in_timed_region=False,
        dynamic_visibility_cache_cleared_between_calls=True,
        warning='12-frame stratified diagnosis; not full-population p95')
    if (out/'timing_manifest.json').exists():
        old=json.loads((out/'timing_manifest.json').read_text())
        assert old['frames']==manifest['frames'] and old['rounds']==args.rounds
    else: dump(out/'timing_manifest.json',manifest)
    _modules(); cold=time.perf_counter(); invoke(records[0],cfg)
    dump(out/'warmup.json',dict(elapsed_s=time.perf_counter()-cold,excluded_from_measurement=True))
    path=out/'measurements.jsonl'; rows=load(path) if path.exists() else []
    completed={(r['frame_key'],r['round']) for r in rows}
    status('S1','REAL_TIMING_RUNNING',completed=len(rows),total=12*args.rounds,cached_baseline=False)
    with path.open('a',encoding='utf-8') as handle:
        for repeat in range(args.rounds):
            order=records if repeat%2==0 else list(reversed(records))
            for record in order:
                if (record['frame_key'],repeat) in completed: continue
                measured=invoke(record,cfg)
                row=dict(frame_key=record['frame_key'],group=group(record),round=repeat,**measured)
                handle.write(json.dumps(row,allow_nan=False)+'\n');handle.flush();rows.append(row)
                dump(out/'status.json',dict(state='RUNNING',completed=len(rows),total=12*args.rounds))
                print(json.dumps(dict(completed=len(rows),total=12*args.rounds,
                    frame=record['frame_key'],elapsed_ms=measured['elapsed_ms'],
                    actual_baseline_calls=measured['actual_baseline_calls'])),flush=True)
    changes=[]
    for record in records:
        same=[r for r in rows if r['frame_key']==record['frame_key']]
        sequences=[tuple(c['candidate_id'] for c in r['prediction']['candidates']) for r in same]
        sweeps=[sum(b['generation'].get('middle_angle_sweep',{}).get('attempted',0)
                    for b in r['baseline_details']) for r in same]
        changes.append(dict(frame_key=record['frame_key'],distinct_outputs=len(set(sequences)),
            sweep_attempts=sweeps,elapsed_ms=[r['elapsed_ms'] for r in same]))
    values=[r['elapsed_ms'] for r in rows]
    summary=dict(frames=12,measurements=len(rows),rounds=args.rounds,
        latency_ms=dict(zip(('p50','p95','p99','max'),map(float,np.percentile(values,[50,95,99,100])))),
        candidate_unstable_frames=sum(r['distinct_outputs']>1 for r in changes),
        wallclock_sweep_count_unstable_frames=sum(len(set(r['sweep_attempts']))>1 for r in changes),
        cached_baseline=False,speedup_claim=False,full500_latency_measured=False)
    dump(out/'summary.json',summary)
    dump(out/'reference_reproducibility.json',changes)
    dump(out/'status.json',dict(state='COMPLETE',**summary))
    status('S1','INITIAL_REAL_TIMING_COMPLETE',summary=summary,
           next='Count actual hot-path calls; distinguish wallclock and numerical variation')
if __name__ == '__main__': main()
