"""S3 exact-cache diagnostic, compared with the full-inference R_work reference."""
import os
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'): os.environ[key]='1'
import json,time,hashlib
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor,as_completed
from .common import ROOT,HISTORY,RUN,load,dump,status
from . import pipeline_regression as runner
from . import geometry_cache
from .regression import signature

def worker(task):
    original=runner.invoke
    def cached(record,cfg,variant):
        started=time.perf_counter()
        with geometry_cache.enabled() as cache:
            measured=original(record,cfg,'R_work')
        measured['elapsed_ms']=1000.*(time.perf_counter()-started)
        measured['geometry_cache']=dict(cache)
        measured['prediction']['variant']='V_mesh_cache'
        return measured
    runner.invoke=cached
    try: row=runner.worker(task)
    finally: runner.invoke=original
    pred=row['stages'].get('inference',{}).get('result',{}).get('prediction')
    row['ordered_candidates_identical']=pred is not None and signature(pred)==signature(task[3]['prediction'])
    dump(Path(task[-1])/'frames'/('%04d.json'%task[0]),row)
    return row

def main():
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument('--scope',choices=['diag64','development','known512'],default='diag64')
    parser.add_argument('--workers',type=int,choices=[1,2,4,6],default=6)
    args=parser.parse_args()
    if not (RUN/'s2/v_j_diag64_v1/summary.json').exists():
        raise RuntimeError('Complete the analytic diagnostic before S3 trials')
    if args.scope!='diag64' and not json.loads((RUN/'s3/mesh_cache_diag64_v1/summary.json').read_text())['passed']:
        raise RuntimeError('Cache diagnostic has not passed')
    refs=runner.reference_rows(args.scope,'V_J')
    data=HISTORY/'p5/confirmation512_v1' if args.scope=='known512' else Path(
        json.loads((HISTORY/'execution_inputs.json').read_text())['active_data'])
    records=load(data/'observations.jsonl');truth={r['frame_key']:r for r in load(data/'hidden_gt.jsonl')}
    if args.scope=='diag64':
        keys={r['frame_key'] for r in load(HISTORY/'p1/A11/observations.jsonl')}
        records=[r for r in records if r['frame_key'] in keys]
    stable=json.loads((RUN/'s0/stable_reference.json').read_text())
    names=('geometry_cache.py','cache_regression.py','pipeline_regression.py','pipeline_variants.py','work_count_reference.py')
    versions=dict(stable['source_versions'])
    versions.update({str(ROOT/'tools/pose_speedup_v01'/n):hashlib.sha256(
        (ROOT/'tools/pose_speedup_v01'/n).read_bytes()).hexdigest() for n in names})
    out=RUN/'s3'/('mesh_cache_'+args.scope+'_v1');out.mkdir(parents=True,exist_ok=True)
    config=dict(parent='R_work',variant='V_mesh_cache',frames=[r['frame_key'] for r in records],
        sources=versions,workers=args.workers,cache_capacity=128,cached_baseline=False)
    if (out/'config.json').exists():
        if json.loads((out/'config.json').read_text())!=config: raise RuntimeError('Resume differs')
    else: dump(out/'config.json',config)
    rows=[];tasks=[]
    for i,r in enumerate(records):
        path=out/'frames'/('%04d.json'%i)
        if path.exists(): rows.append(json.loads(path.read_text(encoding='utf-8')))
        else: tasks.append((i,r,truth[r['frame_key']],refs[r['frame_key']],stable['legacy_config'],
                            'V_mesh_cache',str(out)))
    started=time.perf_counter()
    status('S3','EXACT_CACHE_REGRESSION_RUNNING',completed=len(rows),total=len(records))
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for future in as_completed([pool.submit(worker,t) for t in tasks]):
            rows.append(future.result());s=runner.summarize(rows)
            dump(out/'status.json',dict(state='RUNNING',total=len(records),**s))
            if len(rows)%16==0: print(json.dumps(s),flush=True)
    rows.sort(key=lambda r:r['frame_key'])
    with (out/'results.jsonl').open('w',encoding='utf-8') as handle:
        for r in rows: handle.write(json.dumps(r,allow_nan=False)+'\n')
    s=runner.summarize(rows)
    s.update(scope=args.scope,total=len(records),elapsed_s=time.perf_counter()-started,
        nonidentical_frames=[r['frame_key'] for r in rows if not r.get('ordered_candidates_identical')],
        source_versions_unchanged=all(hashlib.sha256(Path(p).read_bytes()).hexdigest()==h
                                       for p,h in versions.items()),latency_claim=False)
    s['passed']=(len(rows)==len(records) and not s['errors'] and not s['losses']
        and not s['nonidentical_frames'] and s['source_versions_unchanged'])
    dump(out/'summary.json',s);dump(out/'status.json',dict(state='COMPLETE',**s))
    status('S3','EXACT_CACHE_REGRESSION_COMPLETE',summary=s)
    print(json.dumps(s),flush=True)
if __name__=='__main__': main()
