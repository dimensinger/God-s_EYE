"""Full-inference layered geometry regression; no cached baseline inference."""
import os
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[key]='1'
import argparse, hashlib, json, time
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed
from tools.pose_speedup_v01.common import ROOT, HISTORY, RUN as V1, load, dump
from tools.pose_speedup_v01 import pipeline_regression as runner
from tools.pose_speedup_v01.regression import signature
from . import layer_geometry
OUTROOT=ROOT/'artifacts/pose_speedup_v02/20260924_run001'

def worker(task):
    old=runner.invoke
    def layered(record,cfg,variant):
        started=time.perf_counter()
        with layer_geometry.enabled() as report:
            result=old(record,cfg,'R_work')
        result['elapsed_ms']=1000.*(time.perf_counter()-started)
        result['layer_report']=dict(report)
        result['prediction']['variant']='L_exact'
        return result
    runner.invoke=layered
    try: row=runner.worker(task)
    finally: runner.invoke=old
    event=row['stages'].get('inference',{})
    pred=event.get('result',{}).get('prediction')
    row['ordered_candidates_identical']=pred is not None and signature(pred)==signature(task[3]['prediction'])
    dump(Path(task[-1])/'frames'/('%04d.json'%task[0]),row)
    return row

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--scope',choices=['diag64','development','known512'],required=True)
    p.add_argument('--workers',type=int,choices=[1,2,4,6],default=6)
    args=p.parse_args()
    refs=runner.reference_rows(args.scope,'V_J')
    data=HISTORY/'p5/confirmation512_v1' if args.scope=='known512' else Path(
        json.loads((HISTORY/'execution_inputs.json').read_text())['active_data'])
    obs=load(data/'observations.jsonl');gt={r['frame_key']:r for r in load(data/'hidden_gt.jsonl')}
    if args.scope=='diag64':
        keys={r['frame_key'] for r in load(HISTORY/'p1/A11/observations.jsonl')}
        obs=[r for r in obs if r['frame_key'] in keys]
    stable=json.loads((V1/'s0/stable_reference.json').read_text())
    versions=dict(stable['source_versions'])
    names=[ROOT/'tools/pose_speedup_v02'/n for n in ('layer_geometry.py','run_layer_comparison.py')]
    names += [ROOT/'tools/pose_speedup_v01'/n for n in ('pipeline_variants.py','pipeline_regression.py','work_count_reference.py')]
    versions.update({str(n):hashlib.sha256(n.read_bytes()).hexdigest() for n in names})
    for n,d in stable['source_versions'].items():
        if hashlib.sha256(Path(n).read_bytes()).hexdigest()!=d: raise RuntimeError(n)
    out=OUTROOT/'layers'/args.scope;out.mkdir(parents=True,exist_ok=True)
    config=dict(variant='L_exact',parent='R_work',source_versions=versions,
        input=str(data),frames=[r['frame_key'] for r in obs],workers=args.workers,
        capacity_per_side=64,cache_lifetime='one_frame',cached_baseline=False)
    if (out/'config.json').exists():
        if json.loads((out/'config.json').read_text())!=config: raise RuntimeError('Resume differs')
    else: dump(out/'config.json',config)
    if args.scope!='diag64':
        if not json.loads((OUTROOT/'layers/diag64/summary.json').read_text())['passed']:
            raise RuntimeError('Layer diagnostic not passed')
    rows=[];tasks=[]
    for i,r in enumerate(obs):
        f=out/'frames'/('%04d.json'%i)
        if f.exists(): rows.append(json.loads(f.read_text(encoding='utf-8')))
        else: tasks.append((i,r,gt[r['frame_key']],refs[r['frame_key']],
            stable['legacy_config'],'L_exact',str(out)))
    started=time.perf_counter()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for future in as_completed([pool.submit(worker,t) for t in tasks]):
            rows.append(future.result());s=runner.summarize(rows)
            dump(out/'status.json',dict(state='RUNNING',total=len(obs),**s))
            if len(rows)%16==0: print(json.dumps(s),flush=True)
    rows.sort(key=lambda r:r['frame_key'])
    with (out/'results.jsonl').open('w',encoding='utf-8') as f:
        for r in rows: f.write(json.dumps(r,allow_nan=False)+'\n')
    s=runner.summarize(rows)
    s.update(scope=args.scope,total=len(obs),elapsed_s=time.perf_counter()-started,
        nonidentical_frames=[r['frame_key'] for r in rows if not r.get('ordered_candidates_identical')],
        sources_unchanged=all(hashlib.sha256(Path(n).read_bytes()).hexdigest()==d for n,d in versions.items()),
        latency_claim=False,default_replaced=False)
    counts={}
    for r in rows:
        report=r['stages'].get('inference',{}).get('result',{}).get('layer_report',{})
        for k,v in report.items():
            if isinstance(v,int) and 'capacity' not in k and 'retained' not in k:
                counts[k]=counts.get(k,0)+v
    s['layer_counts']=counts
    s['passed']=len(rows)==len(obs) and not s['errors'] and not s['nonidentical_frames'] and s['sources_unchanged']
    dump(out/'summary.json',s);dump(out/'status.json',dict(state='COMPLETE',**s))
    print(json.dumps(s),flush=True)
if __name__=='__main__': main()
