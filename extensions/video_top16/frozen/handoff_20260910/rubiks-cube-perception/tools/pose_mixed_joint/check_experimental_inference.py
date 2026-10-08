"""Validate callable inference against all64 frozen pilot sequences, without GT."""
import os
for name in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'): os.environ[name]='1'
import json,time
from concurrent.futures import ProcessPoolExecutor
from .common import RUN,load,dump

def worker(task):
    obs,cfg,base,expected=task
    from .experimental_inference import solve_frame
    result=solve_frame(obs,cfg,baseline_call=lambda *a:base['prediction'])
    actual=result['candidates'];want=expected['prediction']['candidates']
    equal=[c['candidate_id'] for c in actual]==[c['candidate_id'] for c in want]
    return dict(frame_key=obs['frame_key'],equal=equal,candidates=len(actual),
        work=result['work_counts'],expected_count=len(want))

def main():
    obs=load(RUN/'p1/A11/observations.jsonl')
    base={r['frame_key']:r for r in load(RUN/'p3/baseline_full500_v1/results.jsonl')}
    expected={r['frame_key']:r for r in load(RUN/'p4/balanced_order64_v1/results.jsonl')}
    cfg=json.loads((RUN/'p0/baseline_config.json').read_text());start=time.perf_counter()
    with ProcessPoolExecutor(max_workers=2) as pool:
        rows=list(pool.map(worker,[(o,cfg,base[o['frame_key']],expected[o['frame_key']]) for o in obs]))
    summary=dict(frames=len(rows),passed=all(r['equal'] for r in rows),
        mismatches=[r for r in rows if not r['equal']],checks=rows,elapsed_s=time.perf_counter()-start,
        scope='single ROI; all diagnostic64 inputs; same cached B0; no GT given to inference')
    dump(RUN/'p4/experimental_entry_parity.json',summary)
    print(json.dumps({k:v for k,v in summary.items() if k!='checks'}),flush=True)
    if not summary['passed']: raise SystemExit(1)
if __name__=='__main__': main()
