"""Verify experiment and isolated adapter yield identical single-ROI candidates."""
import os
for name in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'): os.environ[name]='1'
import json,time
from .common import RUN,load,dump
from .portfolio_cache import solve_frame

def main():
    pilot=RUN/'p4/finite64_v1'
    rows={r['frame_key']:r for r in load(pilot/'results.jsonl') if 'exception' not in r}
    obs=load(RUN/'p1/A11/observations.jsonl')
    baseline={r['frame_key']:r for r in load(RUN/'p1/baseline/results.jsonl') if r['condition']=='A11'}
    groups={}
    for o in obs:
        if o['frame_key'] not in rows: continue
        nv=len(o['vertices_xy']);nc=len(o['centers_xy'])
        label='no_center' if nc==0 else ('blocked_centers' if nv<4 else 'legacy_eligible')
        groups.setdefault(label,o)
    cfg=json.loads((RUN/'p0/baseline_config.json').read_text());checks=[];start=time.perf_counter()
    for label,o in groups.items():
        key=o['frame_key'];b=baseline[key]
        for variant in ('M','R5','R8','R12','U_select','U_proposals'):
            actual=solve_frame(o,cfg,variant,baseline_call=lambda record,config:b['prediction'])
            expected=rows[key]['variants'][variant]['candidates']
            fields=('candidate_id','rvec','tvec','theta1_deg','theta2_deg','point_cost','observation_support')
            aa=[{f:c[f] for f in fields} for c in actual['candidates']]
            ee=[{f:c[f] for f in fields} for c in expected]
            checks.append(dict(group=label,frame_key=key,variant=variant,equal=aa==ee))
    result=dict(passed=bool(checks) and all(c['equal'] for c in checks),checks=checks,
                elapsed_s=time.perf_counter()-start,scope='observed single-ROI route representatives')
    dump(RUN/'p4/adapter_parity.json',result);print(json.dumps(result),flush=True)
    if not result['passed']: raise SystemExit(1)
if __name__=='__main__': main()
