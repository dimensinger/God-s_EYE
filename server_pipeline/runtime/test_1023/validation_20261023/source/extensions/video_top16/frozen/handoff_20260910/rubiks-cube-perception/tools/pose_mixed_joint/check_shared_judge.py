"""Verify exact shared-evaluation memoization on completed confirmation outputs."""
import os
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'): os.environ[key]='1'
import json,time
from concurrent.futures import ProcessPoolExecutor
from .common import RUN,load,dump

def check(task):
    row,truth=task
    from .judge_cache import MemoJudge
    judge=MemoJudge(truth)
    baseline=judge(row['baseline_prediction']);new=judge(row['prediction'])
    return dict(frame_key=row['frame_key'],baseline_equal=baseline==row['baseline_judge'],
        new_equal=new==row['judge'],renders=judge.renders,
        without_shared_cache=len(row['baseline_prediction']['candidates'])+len(row['prediction']['candidates']))

def main():
    rows=load(RUN/'p5/paired_confirmation512_v1/results.jsonl')
    truth={r['frame_key']:r for r in load(RUN/'p5/confirmation512_v1/hidden_gt.jsonl')}
    # First four durable records; selection does not inspect accuracy labels.
    chosen=rows[:4];start=time.perf_counter()
    with ProcessPoolExecutor(max_workers=2) as pool:
        checks=list(pool.map(check,[(r,truth[r['frame_key']]) for r in chosen]))
    result=dict(passed=all(r['baseline_equal'] and r['new_equal'] for r in checks),checks=checks,
        elapsed_s=time.perf_counter()-start,changes_to_inference=False,
        scope='Exact equality of both complete judge records; existing memoization implementation')
    dump(RUN/'p5/shared_judge_equivalence.json',result);print(json.dumps(result),flush=True)
    if not result['passed']: raise SystemExit(1)
if __name__=='__main__': main()
