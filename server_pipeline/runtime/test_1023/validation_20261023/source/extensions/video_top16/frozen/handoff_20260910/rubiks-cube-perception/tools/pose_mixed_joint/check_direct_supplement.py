"""Compare direct observation-only entry to the frozen v1 candidate sequences."""
import os
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'): os.environ[key]='1'
import json
from pathlib import Path
from .common import RUN,load,dump
from .online_supplement import solve_frame

def main():
    data=Path(json.loads((RUN/'execution_inputs.json').read_text())['active_data'])
    observations=load(data/'observations.jsonl')
    base={r['frame_key']:r for r in load(RUN/'p3/baseline_full500_v1/results.jsonl')}
    parent=RUN/'p4/full500_M_supplement_U_v1'
    references={'M_supplement_U':{r['frame_key']:r for r in load(parent/'results.jsonl')},
        'M_supplement':{r['frame_key']:r for r in load(parent/'components/M_supplement/results.jsonl')}}
    cfg=json.loads((RUN/'p0/baseline_config.json').read_text());groups={}
    for o in observations:
        nv,nc=len(o['vertices_xy']),len(o['centers_xy']);k=o['frame_key']
        support=max((c['observation_support'] for c in base[k]['prediction']['candidates']),default=0)
        group=('vertex_only' if nc==0 and nv>=4 else 'blocked' if nv<4 or nc==0
            else 'gap' if nc>=2 and support<nv+nc else 'explained')
        groups.setdefault(group,o)
    checks=[]
    for group,o in groups.items():
        key=o['frame_key']
        for variant,rows in references.items():
            actual=solve_frame(o,cfg,variant,baseline_call=lambda *a:base[key]['prediction'])
            expected=rows[key]['prediction']['candidates']
            equal=[c['candidate_id'] for c in actual['candidates']]==[c['candidate_id'] for c in expected]
            checks.append(dict(group=group,frame_key=key,variant=variant,equal=equal,
                candidate_count=len(actual['candidates']),work=actual['work_counts']))
    result=dict(passed=all(c['equal'] for c in checks),checks=checks,
        scope='four observation-defined input groups; cached baseline callback; no GT supplied')
    dump(RUN/'p4/direct_supplement_parity_v1.json',result)
    print(json.dumps(result),flush=True)
    if not result['passed']: raise SystemExit(1)
if __name__=='__main__': main()
