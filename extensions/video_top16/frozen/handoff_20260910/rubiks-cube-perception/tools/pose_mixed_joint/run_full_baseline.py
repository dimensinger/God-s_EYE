"""Complete corrected-data B0 once; reuse identical saved A11 inputs only."""
import os
for name in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'): os.environ[name]='1'
import argparse,json,time,traceback,hashlib
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor,as_completed
from .common import ROOT,RUN,load,dump

def worker(task):
    from tools.pose_joint_error.run_visibility_validation import worker as run
    obs,gt,cfg=task
    result=run((obs,gt,cfg));result['frame_key']=obs['frame_key']
    result['origin']='corrected_full500_B0';return result

def main():
    p=argparse.ArgumentParser();p.add_argument('--workers',type=int,default=4);args=p.parse_args()
    data=Path(json.loads((RUN/'execution_inputs.json').read_text())['active_data'])
    obs=load(data/'observations.jsonl');gt={r['frame_key']:r for r in load(data/'hidden_gt.jsonl')}
    om={r['frame_key']:r for r in obs};assert len(om)==len(obs)==500
    cfg=json.loads((RUN/'p0/baseline_config.json').read_text())
    out=RUN/'p3/baseline_full500_v1';out.mkdir(parents=True,exist_ok=True)
    fingerprint=hashlib.sha256((data/'observations.jsonl').read_bytes()).hexdigest()
    manifest=dict(input=str(data),input_fingerprint=fingerprint,config=cfg)
    if (out/'config.json').exists(): assert json.loads((out/'config.json').read_text())==manifest
    else: dump(out/'config.json',manifest)
    rows=load(out/'results.jsonl') if (out/'results.jsonl').exists() else []
    done={r['frame_key'] for r in rows};assert len(done)==len(rows)
    cached_obs={r['frame_key']:r for r in load(RUN/'p1/A11/observations.jsonl')}
    cached_gt={r['frame_key']:r for r in load(RUN/'p1/A11/hidden_gt.jsonl')}
    start=time.perf_counter()
    def report(state):
        summary=dict(state=state,completed=len(rows),total=500,
            hits=sum(r['judge']['top16_hit'] for r in rows),
            top1=sum(r['judge']['first_hit_rank']==1 for r in rows),
            errors=sum('exception' in r for r in rows),elapsed_this_run_s=time.perf_counter()-start,
            reused=sum(r.get('origin')=='cached_identical_A11' for r in rows))
        dump(out/'status.json',summary);print(json.dumps(summary),flush=True);return summary
    with (out/'results.jsonl').open('a',encoding='utf-8') as handle:
        for r in load(RUN/'p1/baseline/results.jsonl'):
            if r['condition']!='A11' or r['frame_key'] in done: continue
            k=r['frame_key'];assert om[k]==cached_obs[k]
            assert gt[k]['scene']==cached_gt[k]['scene']
            row={key:r[key] for key in ('prediction','judge','audit')}
            row.update(frame_key=k,origin='cached_identical_A11')
            rows.append(row);done.add(k);handle.write(json.dumps(row,allow_nan=False)+'\n');handle.flush()
        report('RUNNING')
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            futures={pool.submit(worker,(o,gt[o['frame_key']],cfg)):o['frame_key'] for o in obs if o['frame_key'] not in done}
            for future in as_completed(futures):
                k=futures[future]
                try: row=future.result()
                except Exception:
                    row=dict(frame_key=k,exception=traceback.format_exc(),prediction=dict(candidates=[]),
                        judge=dict(top16_hit=False,first_hit_rank=None),origin='FAILED_B0')
                rows.append(row);handle.write(json.dumps(row,allow_nan=False)+'\n');handle.flush()
                if len(rows)%20==0: report('RUNNING')
    assert len({r['frame_key'] for r in rows})==500
    summary=report('COMPLETE');dump(out/'summary.json',summary)
if __name__=='__main__': main()
