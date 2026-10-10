"""Check the full-run worker against already frozen pilot outputs."""
import os
for name in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'): os.environ[name]='1'
import json
from concurrent.futures import ProcessPoolExecutor
from .common import RUN,load,dump
from .run_supplement_full_paired import paired_worker

def main():
    obs=load(RUN/'p1/A11/observations.jsonl');gt={r['frame_key']:r for r in load(RUN/'p1/A11/hidden_gt.jsonl')}
    baseline={r['frame_key']:r for r in load(RUN/'p1/baseline/results.jsonl') if r['condition']=='A11'}
    expected={r['frame_key']:r for r in load(RUN/'p4/supplement64_v1/results.jsonl')}
    groups={}
    for o in obs:
        nv=len(o['vertices_xy']);nc=len(o['centers_xy']);k=o['frame_key']
        best=max((c['observation_support'] for c in baseline[k]['prediction']['candidates']),default=0)
        group='blocked' if nv<4 or nc==0 else ('support_gap' if nc>=2 and best<nv+nc else 'explained')
        groups.setdefault(group,o)
    checks=[]
    with ProcessPoolExecutor(max_workers=2) as pool:
        futures=[(group,o['frame_key'],pool.submit(paired_worker,(o,gt[o['frame_key']],baseline[o['frame_key']],'M_supplement_U'))) for group,o in groups.items()]
        for group,k,future in futures:
            actual=future.result();want=expected[k]['variants']
            checks.append(dict(group=group,frame_key=k,
                primary_equal=[c['candidate_id'] for c in actual['prediction']['candidates']]==[c['candidate_id'] for c in want['M_supplement_U']['candidates']],
                component_equal=[c['candidate_id'] for c in actual['component_prediction']['candidates']]==[c['candidate_id'] for c in want['M_supplement']['candidates']],
                judge_equal=actual['judge']==want['M_supplement_U']['judge'] and actual['component_judge']==want['M_supplement']['judge']))
    result=dict(passed=all(c['primary_equal'] and c['component_equal'] and c['judge_equal'] for c in checks),checks=checks)
    dump(RUN/'p4/selected_worker_parity.json',result);print(json.dumps(result),flush=True)
    if not result['passed']: raise SystemExit(1)
if __name__=='__main__': main()
