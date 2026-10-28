"""Extend the already-positive frozen v1 pilot to all entry-blocked observations."""
import os
for name in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'): os.environ[name]='1'
import json,hashlib,time,traceback,argparse
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor,as_completed
from .common import ROOT,RUN,load,dump
from .mixed_initializers import generate_mixed

def worker(task):
    obs,gt,cfg=task
    from tools.pose_joint_error.run_p3_baseline import sub_observation
    from .judge_cache import MemoJudge
    sub=sub_observation(obs,obs['observed_rois'][0]);pred=generate_mixed(sub,cfg)
    result=MemoJudge(gt)(pred) if pred['candidates'] else None
    return dict(frame_key=obs['frame_key'],prediction=pred,judge=result,
                fallback_required=not bool(pred['candidates']))

def main():
    p=argparse.ArgumentParser();p.add_argument('--workers',type=int,default=2);args=p.parse_args()
    pilot=RUN/'p3/pilot64_v1';s=json.loads((pilot/'summary.json').read_text())
    assert s['new_hits']>s['baseline_hits'] and not s['errors']
    for name,digest in json.loads((pilot/'source_versions.json').read_text()).items():
        assert hashlib.sha256((ROOT/'tools/pose_mixed_joint'/name).read_bytes()).hexdigest()==digest
    cfg=json.loads((pilot/'config.json').read_text())['generator']
    data=Path(json.loads((RUN/'execution_inputs.json').read_text())['active_data'])
    obs=load(data/'observations.jsonl');gt={r['frame_key']:r for r in load(data/'hidden_gt.jsonl')}
    assert all(len(o['observed_rois'])==1 for o in obs)
    selected=[o for o in obs if len(o['vertices_xy'])<4 or not len(o['centers_xy'])]
    keys={o['frame_key'] for o in selected};out=RUN/'p3/frozen_m_full_entries_v1'
    out.mkdir(parents=True,exist_ok=False);dump(out/'config.json',dict(generator=cfg,input=str(data),source='unchanged positive pilot64_v1'))
    po={o['frame_key']:o for o in load(RUN/'p1/A11/observations.jsonl')};om={o['frame_key']:o for o in obs}
    rows=[];done=set();start=time.perf_counter()
    def progress(state):
        value=dict(state=state,completed=len(rows),total=len(selected),errors=sum('exception' in r for r in rows),
            generated_hits=sum(bool(r.get('judge') and r['judge']['top16_hit']) for r in rows),
            fallback_frames=sum(r.get('fallback_required',False) for r in rows),elapsed_s=time.perf_counter()-start)
        dump(out/'status.json',value);print(json.dumps(value),flush=True);return value
    with (out/'results.jsonl').open('w',encoding='utf-8') as f:
        for row in load(pilot/'results.jsonl'):
            k=row['frame_key']
            if k not in keys: continue
            assert om[k]==po[k]
            fallback=row['route']=='no_new_proposal_keep_B0'
            r=dict(frame_key=k,prediction=row['new_generation'] if fallback else row['prediction'],
                judge=None if fallback else row['judge'],fallback_required=fallback,origin='cached_identical_pilot')
            rows.append(r);done.add(k);f.write(json.dumps(r,allow_nan=False)+'\n')
        f.flush();progress('RUNNING')
        with ProcessPoolExecutor(max_workers=args.workers) as executor:
            futures={executor.submit(worker,(o,gt[o['frame_key']],cfg)):o['frame_key'] for o in selected if o['frame_key'] not in done}
            for future in as_completed(futures):
                try: r=future.result()
                except Exception: r=dict(frame_key=futures[future],exception=traceback.format_exc())
                rows.append(r);f.write(json.dumps(r,allow_nan=False)+'\n');f.flush()
                if len(rows)%10==0: progress('RUNNING')
    dump(out/'summary.json',progress('COMPLETE'))
if __name__=='__main__': main()
