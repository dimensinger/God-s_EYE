"""Resume-safe full known-data regression of the already tested batched layers."""
import os
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[key] = '1'
import argparse, hashlib, json, time
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed
from tools.pose_speedup_v01.common import ROOT,HISTORY,RUN as V1,load,dump
from tools.pose_speedup_v01 import pipeline_regression as runner
from tools.pose_mixed_joint.safe_execution import progress_snapshot
from .run_batched_comparison import worker
from . import run_batched_comparison, run_layer_comparison, layer_geometry, layer_geometry_batched
ROOT_OUT = ROOT/'artifacts/pose_speedup_v02/20260924_run001/layers_batched'

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--scope',choices=['development','known512'],required=True)
    parser.add_argument('--workers',type=int,choices=[1,2,4,6],default=6)
    args = parser.parse_args()
    if not json.loads((ROOT_OUT/'diag64/summary.json').read_text())['passed']:
        raise RuntimeError('Batched diagnostic not passed')
    refs = runner.reference_rows(args.scope,'V_J')
    stable = json.loads((V1/'s0/stable_reference.json').read_text())
    data = HISTORY/'p5/confirmation512_v1' if args.scope=='known512' else Path(
        json.loads((HISTORY/'execution_inputs.json').read_text())['active_data'])
    records = load(data/'observations.jsonl')
    truth = {r['frame_key']:r for r in load(data/'hidden_gt.jsonl')}
    versions = dict(stable['source_versions'])
    paths = [Path(__file__),Path(run_batched_comparison.__file__),
             Path(run_layer_comparison.__file__),Path(layer_geometry.__file__),
             Path(layer_geometry_batched.__file__),
             ROOT/'tools/pose_speedup_v01/pipeline_variants.py',
             ROOT/'tools/pose_speedup_v01/pipeline_regression.py',
             ROOT/'tools/pose_speedup_v01/work_count_reference.py']
    versions.update({str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths})
    for p,h in stable['source_versions'].items():
        if hashlib.sha256(Path(p).read_bytes()).hexdigest()!=h:
            raise RuntimeError('Frozen source changed: '+p)
    out = ROOT_OUT/args.scope
    out.mkdir(parents=True,exist_ok=True)
    config = dict(variant='L_exact_batched',parent='R_work',scope=args.scope,
        frames=[r['frame_key'] for r in records],sources=versions,workers=args.workers,
        cached_baseline=False,independent_confirmation=False,latency_claim=False)
    if (out/'config.json').exists():
        if json.loads((out/'config.json').read_text())!=config:
            raise RuntimeError('Resume configuration differs')
    else:
        dump(out/'config.json',config)
    rows=[]; tasks=[]
    for i,record in enumerate(records):
        target=out/'frames'/('%04d.json'%i)
        if target.exists():
            row=json.loads(target.read_text(encoding='utf-8'))
            if row['frame_key']!=record['frame_key']: raise RuntimeError('Frame identity mismatch')
            rows.append(row)
        else:
            tasks.append((i,record,truth[record['frame_key']],refs[record['frame_key']],
                          stable['legacy_config'],'L_exact_batched',str(out)))
    started=time.perf_counter()
    progress_snapshot(out/'status.json',dict(state='RUNNING',total=len(records),**runner.summarize(rows)))
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for future in as_completed([pool.submit(worker,t) for t in tasks]):
            rows.append(future.result())
            progress=dict(state='RUNNING',total=len(records),**runner.summarize(rows))
            progress_snapshot(out/'status.json',progress)
            if len(rows)%32==0: print(json.dumps(progress),flush=True)
    rows.sort(key=lambda r:r['frame_key'])
    with (out/'results.jsonl').open('w',encoding='utf-8') as handle:
        for row in rows: handle.write(json.dumps(row,allow_nan=False)+'\n')
    summary=runner.summarize(rows)
    summary.update(scope=args.scope,total=len(records),variant='L_exact_batched',
        elapsed_s=time.perf_counter()-started,
        nonidentical_frames=[r['frame_key'] for r in rows if not r.get('ordered_candidates_identical')],
        sources_unchanged=all(hashlib.sha256(Path(p).read_bytes()).hexdigest()==h for p,h in versions.items()),
        independent_confirmation=False,default_replaced=False,latency_claim=False)
    summary['passed']=(len(rows)==len(records) and len({r['frame_key'] for r in rows})==len(rows)
        and not summary['errors'] and not summary['nonidentical_frames'] and summary['sources_unchanged'])
    dump(out/'summary.json',summary)
    progress_snapshot(out/'status.json',dict(state='COMPLETE',**summary))
    print(json.dumps(summary),flush=True)

if __name__=='__main__':
    main()
