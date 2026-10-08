"""Checkpointed paired B0 diagnostics; no new solver is selected here."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['OMP_NUM_THREADS']='1'
os.environ['MKL_NUM_THREADS']='1'
import argparse, json, hashlib, time, traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
import numpy as np
from .common import RUN,load,dump,status

def worker(task):
    condition,obs,gt,cfg=task
    from tools.pose_joint_error.run_visibility_validation import worker as baseline_worker
    from tools.top64_uniform_error import solver as legacy
    previous=legacy._legal_only; captured={}
    def collect(items,geometry):
        result=previous(items,geometry)
        if condition=='A11': captured['items']=list(result)
        return result
    legacy._legal_only=collect
    try:
        result=baseline_worker((obs,gt,cfg))
    finally: legacy._legal_only=previous
    pool=sorted(captured.get('items',[]),key=legacy._rank)
    saved=[]
    for item in pool[:512]:
        q=np.asarray(item['q'],float); m=item['match']
        saved.append(dict(rank=len(saved)+1,rvec=q[:3].tolist(),tvec=q[3:6].tolist(),axis='z',
            theta1_deg=float(np.degrees(q[6])),theta2_deg=float(np.degrees(q[7])),
            candidate_id=hashlib.sha1(np.ascontiguousarray(q).view(np.uint8)).hexdigest()[:16],
            source=item['source'],observation_support=m.vertices.correct_count+m.centers.correct_count,
            point_cost=float(item['cost'])))
    return dict(condition=condition,frame_key=obs['frame_key'],**result,
        retained_pool=saved,pool_total_at_capture=len(pool),pool_saved_limit=512,
        pool_note='Offline retained pool, not extra formal outputs; truncated pools are not exhaustive.')

def main():
    p=argparse.ArgumentParser();p.add_argument('--workers',type=int,default=4);a=p.parse_args()
    cfg=json.loads((RUN/'p0/baseline_config.json').read_text())
    cfg.update(self_visibility=True,record_before_middle=False)
    out=RUN/'p1/baseline';out.mkdir(parents=True,exist_ok=True)
    path=out/'results.jsonl';rows=load(path) if path.exists() else []
    done={(r['condition'],r['frame_key']) for r in rows};tasks=[]
    assert len(done)==len(rows),'Duplicate checkpoint keys'
    for condition in ('A00','A10','A01','A11'):
        obs=load(RUN/'p1'/condition/'observations.jsonl')
        gt={r['frame_key']:r for r in load(RUN/'p1'/condition/'hidden_gt.jsonl')}
        for o in obs:
            if (condition,o['frame_key']) not in done: tasks.append((condition,o,gt[o['frame_key']],cfg))
    dump(out/'config.json',dict(solver=cfg,workers=a.workers,pool_capture='A11_only',
        command='python -m tools.pose_mixed_joint.run_p1 --workers '+str(a.workers)))
    start=time.perf_counter()
    def progress(state):
        counts={c:dict(completed=sum(r['condition']==c for r in rows),
            hits=sum(r['condition']==c and r['judge']['top16_hit'] for r in rows))
            for c in ('A00','A10','A01','A11')}
        row=dict(state=state,completed=len(rows),total=256,conditions=counts,
                 elapsed_this_invocation_s=time.perf_counter()-start,
                 errors=sum('exception' in r for r in rows))
        dump(out/'status.json',row)
        if len(rows)%8==0 or state!='RUNNING': print(json.dumps(row),flush=True)
        return row
    progress('RUNNING')
    from tools.pose_joint_error.run_visibility_validation import initialize
    try:
        with path.open('a',encoding='utf-8') as handle:
            with ProcessPoolExecutor(max_workers=a.workers,initializer=initialize) as pool:
                futures={pool.submit(worker,t):(t[0],t[1]['frame_key']) for t in tasks}
                for future in as_completed(futures):
                    condition,key=futures[future]
                    try: row=future.result()
                    except Exception:
                        row=dict(condition=condition,frame_key=key,exception=traceback.format_exc(),
                            prediction=dict(frame_key=key,candidates=[],status='EXCEPTION'),
                            judge=dict(frame_key=key,top16_hit=False,first_hit_rank=None,candidates=[]))
                    handle.write(json.dumps(row,ensure_ascii=False,allow_nan=False)+'\n');handle.flush()
                    rows.append(row);progress('RUNNING')
        final=progress('COMPLETE' if len(rows)==256 and not any('exception' in r for r in rows) else 'COMPLETE_WITH_ERRORS')
        dump(out/'summary.json',final)
        status('p1','BASELINE_SOLVES_FINISHED_DIAGNOSIS_PENDING',baseline=final,
               pending=['constraint_analysis','limited_pool_diagnosis'],next='summarize paired evidence')
    except BaseException:
        progress('INTERRUPTED');raise
if __name__=='__main__': main()
