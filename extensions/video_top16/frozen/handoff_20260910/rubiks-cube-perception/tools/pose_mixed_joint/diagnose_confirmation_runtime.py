"""Infrastructure-only phase timing on the first unfinished frame; no algorithm edits."""
import os
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'): os.environ[key]='1'
import json,time
from .common import RUN,load

def main():
    data=RUN/'p5/confirmation512_v1';done={r['frame_key'] for r in load(RUN/'p5/paired_confirmation512_v1/results.jsonl')}
    obs=next(o for o in load(data/'observations.jsonl') if o['frame_key'] not in done)
    truth=next(g for g in load(data/'hidden_gt.jsonl') if g['frame_key']==obs['frame_key'])
    cfg=json.loads((RUN/'p5/frozen_balanced_solver.json').read_text())['legacy_config']
    from tools.pose_joint_error import run_p3_baseline as bridge
    from tools.top64_uniform_error.solver import solve_observation
    from tools.pose_joint_error.run_visibility_validation import initialize,judge
    from .experimental_inference import solve_frame
    initialize();bridge.solve_one_roi=lambda record,config,*a:solve_observation(record,config)
    start=time.perf_counter()
    print('DIAGNOSTIC_ONLY_NOT_FORMAL_RESULT',obs['frame_key'],flush=True)
    print('START_BASELINE',flush=True)
    base=bridge.solve_frame(obs,cfg,None)
    print('END_BASELINE',time.perf_counter()-start,flush=True)
    print('START_NEW_INFERENCE',flush=True)
    predicted=solve_frame(obs,cfg,baseline_call=lambda *a:base)
    print('END_NEW_INFERENCE',time.perf_counter()-start,flush=True)
    print('START_BASELINE_JUDGE',flush=True)
    old_judge=judge(truth,base)
    print('END_BASELINE_JUDGE',time.perf_counter()-start,flush=True)
    print('START_NEW_JUDGE',flush=True)
    new_judge=judge(truth,predicted)
    print('END_NEW_JUDGE',time.perf_counter()-start,flush=True)
if __name__=='__main__':
    import faulthandler
    faulthandler.enable();faulthandler.dump_traceback_later(45,repeat=True)
    try: main()
    finally: faulthandler.cancel_dump_traceback_later()
