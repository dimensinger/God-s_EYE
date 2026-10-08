"""S4 raw-pool audit only. No GT, speed claim, or final Top16 rule changes."""
import os
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'): os.environ[key]='1'
import argparse,hashlib,json,time
from contextlib import nullcontext
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor,as_completed
import cv2
import numpy as np
from .common import ROOT,HISTORY,RUN,load,dump,status
from . import support_bound
from tools.top64_uniform_error import solver
from tools.pose_joint_error.run_p3_baseline import sub_observation
from tools.a192_pose_iou_validation.candidate_visibility import ACTIVE_IMAGE,_cached

def generate(record,cfg,mode):
    sub=sub_observation(record,record['observed_rois'][0])
    v,_=solver.canonical_points(sub['vertices_xy']);c,_=solver.canonical_points(sub['centers_xy'])
    budget=solver.WorkBudget(cfg['system_solve_limit'],cfg['raw_root_limit'],cfg['refine_limit'],cfg['local_seed_limit'])
    token=ACTIVE_IMAGE.set(tuple(sub['image_size']));_cached.cache_clear()
    try:
        with (nullcontext([]) if mode=='off' else support_bound.enabled(mode)) as reports:
            items,diagnostic=solver._generate_initial(v,c,np.asarray(sub['K'],float),budget,
                cfg.get('route_mode','first'),periodic_angles=cfg.get('periodic_angles',True),
                schedule_mode=cfg.get('schedule_mode','legacy'))
    finally: ACTIVE_IMAGE.reset(token)
    return dict(signature=[(str(x['source_key']),hashlib.sha256(np.asarray(x['q'],float).tobytes()).hexdigest(),
        float(x['cost']),x['match'].vertices.correct_count+x['match'].centers.correct_count) for x in items],
        systems=budget.system_solves,raw_roots=budget.raw_roots,diagnostics=diagnostic,reports=reports)

def worker(task):
    index,record,cfg,mode,out=task;cv2.setNumThreads(1)
    from .result_journal import Journal
    journal=Journal(Path(out)/'frames'/('%04d.jsonl'%index))
    def reference():
        if mode=='observe': return generate(record,cfg,'off')
        row=json.loads((RUN/'s4/raw_observe64_v1/frames'/('%04d.json'%index)).read_text())
        if row['frame_key']!=record['frame_key']: raise RuntimeError('Frame order differs')
        return row['stages']['reference']['result']
    ref=journal.call('reference',reference)
    measured=journal.call('candidate',lambda:generate(record,cfg,mode))
    equal=False;control=False
    if ref['state']==measured['state']=='COMPLETE':
        a,b=ref['result'],measured['result']
        equal=list(map(tuple,a['signature']))==list(map(tuple,b['signature']))
        control=all(a[k]==b[k] for k in ('systems','raw_roots','diagnostics'))
    row=dict(frame_key=record['frame_key'],mode=mode,stages=journal.completed,
             raw_pool_identical=equal,control_identical=control,passed=equal and control)
    dump(Path(out)/'frames'/('%04d.json'%index),row)
    return row

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--mode',choices=['observe','active'],required=True)
    parser.add_argument('--workers',type=int,choices=[1,2,4,6],default=6)
    args=parser.parse_args()
    if not json.loads((RUN/'s3/mesh_cache_development_v1/summary.json').read_text())['passed']:
        raise RuntimeError('Complete the preceding cache regression first')
    if args.mode=='active' and not json.loads((RUN/'s4/raw_observe64_v1/summary.json').read_text())['passed']:
        raise RuntimeError('Observation-only bound verification must pass first')
    records=load(HISTORY/'p1/A11/observations.jsonl')
    cfg=json.loads((RUN/'s0/stable_reference.json').read_text())['legacy_config']
    out=RUN/'s4'/('raw_'+args.mode+'64_v1');out.mkdir(parents=True,exist_ok=True)
    versions={str(ROOT/'tools/pose_speedup_v01'/n):hashlib.sha256(
        (ROOT/'tools/pose_speedup_v01'/n).read_bytes()).hexdigest()
        for n in ('support_bound.py','raw_bound_audit.py')}
    config=dict(mode=args.mode,frames=[r['frame_key'] for r in records],cfg=cfg,
        sources=versions,workers=args.workers,GT_loaded=False,latency_claim=False)
    if (out/'config.json').exists():
        if json.loads((out/'config.json').read_text())!=config: raise RuntimeError('Resume differs')
    else: dump(out/'config.json',config)
    rows=[];tasks=[]
    for i,r in enumerate(records):
        path=out/'frames'/('%04d.json'%i)
        if path.exists(): rows.append(json.loads(path.read_text(encoding='utf-8')))
        else: tasks.append((i,r,cfg,args.mode,str(out)))
    status('S4','RAW_BOUND_AUDIT_RUNNING',mode=args.mode,completed=len(rows),total=64)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for future in as_completed([pool.submit(worker,t) for t in tasks]):
            rows.append(future.result())
            progress=dict(completed=len(rows),total=64,failed=sum(not r['passed'] for r in rows))
            dump(out/'status.json',dict(state='RUNNING',**progress))
            if len(rows)%16==0: print(json.dumps(progress),flush=True)
    rows.sort(key=lambda r:r['frame_key'])
    with (out/'results.jsonl').open('w',encoding='utf-8') as handle:
        for r in rows: handle.write(json.dumps(r,allow_nan=False)+'\n')
    reports=[p for r in rows for p in r['stages'].get('candidate',{}).get('result',{}).get('reports',[])]
    versions.update(json.loads((RUN/'s0/stable_reference.json').read_text())['source_versions'])
    unchanged=all(hashlib.sha256(Path(p).read_bytes()).hexdigest()==h for p,h in versions.items())
    summary=dict(mode=args.mode,frames=len(rows),passed=len(rows)==64 and all(r['passed'] for r in rows) and unchanged,
        failed_frames=[r['frame_key'] for r in rows if not r['passed']],
        counts={k:sum(p[k] for p in reports) for k in ('proposals_seen','upper_checks','potential_skips',
                  'exact_calls','actual_skips','bound_violations')},
        source_versions_unchanged=unchanged,GT_loaded=False,latency_claim=False,
        scope='Raw-generation pool and control only; complete pipeline validation still required')
    dump(out/'summary.json',summary);dump(out/'status.json',dict(state='COMPLETE',**summary))
    status('S4','RAW_BOUND_AUDIT_COMPLETE',summary=summary)
    print(json.dumps(summary),flush=True)
if __name__=='__main__': main()
