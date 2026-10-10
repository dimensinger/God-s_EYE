"""Observe D4 refinement groups while executing every original refinement."""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'): os.environ[k]='1'
import json, time, hashlib, traceback
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor,as_completed
import numpy as np
from tools.pose_speedup_v01.common import ROOT,HISTORY,RUN as V1,load,dump
from tools.pose_speedup_v01.pipeline_variants import invoke
from tools.pose_speedup_v01.regression import signature
from tools.top64_uniform_error import solver
from .candidate_groups import group_candidates
OUT=ROOT/'artifacts/pose_speedup_v02/20260924_run001/groups_observe64'

def worker(task):
    index,record,cfg,expected=task
    import cv2
    cv2.setNumThreads(1);captured=[];calls=[];old_d=solver._distinct;old_r=solver.refine_state
    def distinct(items,*args,**kwargs):
        result=old_d(items,*args,**kwargs)
        if not captured:
            chosen=result[:cfg['refine_limit']]
            try:
                grouping=group_candidates(chosen,np.asarray(record['K']))
                grouping['sources']=[str(c['source_key']) for c in chosen]
            except Exception: grouping=dict(error=traceback.format_exc())
            captured.append(grouping)
        return result
    def refine(*args,**kwargs):
        result=old_r(*args,**kwargs)
        calls.append(dict(start_state=np.asarray(args[0]).tolist(),success=bool(result.success),
            support=result.match.vertices.correct_count+result.match.centers.correct_count,
            cost=float(result.match.cost_per_observation),end_state=result.q.tolist()))
        return result
    solver._distinct=distinct;solver.refine_state=refine
    started=time.perf_counter()
    try:
        value=invoke(record,cfg,'R_work')
        row=dict(frame_key=record['frame_key'],groups=captured,refinement_results=calls,
            prediction=value['prediction'],identical=signature(value['prediction'])==signature(expected),
            elapsed_s=time.perf_counter()-started,actual_refinements=len(calls),
            grouping_only=True,no_optimization_skipped=True,latency_claim=False)
    except Exception:
        row=dict(frame_key=record['frame_key'],exception=traceback.format_exc(),identical=False)
    finally: solver._distinct=old_d;solver.refine_state=old_r
    dump(OUT/'frames'/('%04d.json'%index),row)
    return row

def main():
    records=load(HISTORY/'p1/A11/observations.jsonl')
    refs={r['frame_key']:r['stages']['inference']['result']['prediction']
        for r in load(V1/'s1/r_work_development_v1/results.jsonl')}
    stable=json.loads((V1/'s0/stable_reference.json').read_text())
    sources=dict(stable['source_versions'])
    paths=[Path(__file__),ROOT/'tools/pose_speedup_v02/candidate_groups.py']
    sources.update({str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths})
    for name,d in sources.items():
        if hashlib.sha256(Path(name).read_bytes()).hexdigest()!=d: raise RuntimeError(name)
    OUT.mkdir(parents=True,exist_ok=True)
    config=dict(frames=[r['frame_key'] for r in records],sources=sources,workers=2,
        parent='R_work',scope='D4 only; all original refinements still execute')
    if (OUT/'config.json').exists():
        if json.loads((OUT/'config.json').read_text())!=config: raise RuntimeError('Resume differs')
    else: dump(OUT/'config.json',config)
    rows=[];tasks=[]
    for i,r in enumerate(records):
        f=OUT/'frames'/('%04d.json'%i)
        if f.exists(): rows.append(json.loads(f.read_text(encoding='utf-8')))
        else: tasks.append((i,r,stable['legacy_config'],refs[r['frame_key']]))
    with ProcessPoolExecutor(max_workers=2) as pool:
        for future in as_completed([pool.submit(worker,t) for t in tasks]):
            rows.append(future.result())
            progress=dict(state='RUNNING',completed=len(rows),total=64)
            dump(OUT/'status.json',progress)
            if len(rows)%16==0: print(json.dumps(progress),flush=True)
    rows.sort(key=lambda r:r['frame_key'])
    with (OUT/'results.jsonl').open('w',encoding='utf-8') as f:
        for row in rows: f.write(json.dumps(row,allow_nan=False)+'\n')
    groups=[g for r in rows for g in r.get('groups',[]) if 'error' not in g]
    summary=dict(frames=len(rows),identical_frames=sum(r['identical'] for r in rows),
        errors=[r['frame_key'] for r in rows if 'exception' in r or any('error' in g for g in r.get('groups',[]))],
        original_starts=sum(g['original_starts'] for g in groups),
        priority_starts=sum(len(g['priority_starts']) for g in groups))
    summary.update(actual_refinements=sum(r.get('actual_refinements',0) for r in rows),
        potential_deferred=sum(len(g['deferred_starts']) for g in groups),
        sources_unchanged=all(hashlib.sha256(Path(p).read_bytes()).hexdigest()==d for p,d in sources.items()),
        grouping_only=True,no_optimization_skipped=True,latency_claim=False,
        representative_scheduler_implemented=False,default_replaced=False)
    summary['passed']=len(rows)==64 and summary['identical_frames']==64 and not summary['errors'] and summary['sources_unchanged']
    dump(OUT/'summary.json',summary);dump(OUT/'status.json',dict(state='COMPLETE',**summary))
    print(json.dumps(summary),flush=True)
if __name__=='__main__': main()
