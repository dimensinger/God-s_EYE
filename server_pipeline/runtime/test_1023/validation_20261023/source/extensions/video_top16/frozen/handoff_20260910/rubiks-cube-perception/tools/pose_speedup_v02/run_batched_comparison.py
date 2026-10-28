"""Full-inference correctness check for exact batched layer assembly."""
import os
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'): os.environ[key]='1'
import json, hashlib
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed
from tools.pose_speedup_v01.common import ROOT,HISTORY,RUN as V1,load,dump
from tools.pose_speedup_v01 import pipeline_regression as runner
from . import run_layer_comparison as previous
from . import layer_geometry_batched
OUT = ROOT/'artifacts/pose_speedup_v02/20260924_run001/layers_batched/diag64'

def worker(task):
    old = previous.layer_geometry
    previous.layer_geometry = layer_geometry_batched
    try:
        row = previous.worker(task)
    finally:
        previous.layer_geometry = old
    row['geometry_implementation'] = 'L_exact_batched'
    dump(Path(task[-1])/'frames'/('%04d.json'%task[0]), row)
    return row

def main():
    import cv2
    cv2.setNumThreads(1)
    records = load(HISTORY/'p1/A11/observations.jsonl')
    refs = runner.reference_rows('diag64','V_J')
    stable = json.loads((V1/'s0/stable_reference.json').read_text())
    data = Path(json.loads((HISTORY/'execution_inputs.json').read_text())['active_data'])
    truth = {r['frame_key']:r for r in load(data/'hidden_gt.jsonl')}
    versions = dict(stable['source_versions'])
    paths = [Path(__file__), Path(previous.__file__), Path(layer_geometry_batched.__file__),
        ROOT/'tools/pose_speedup_v02/layer_geometry.py',
        ROOT/'tools/pose_speedup_v01/pipeline_variants.py',
        ROOT/'tools/pose_speedup_v01/work_count_reference.py']
    versions.update({str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths})
    config = dict(variant='L_exact_batched', parent='R_work', sources=versions,
        frames=[r['frame_key'] for r in records],workers=2,cached_baseline=False,
        timing_claim=False, change='Only replace nine separate matrix calls by batched matmul')
    for p,h in stable['source_versions'].items():
        if hashlib.sha256(Path(p).read_bytes()).hexdigest()!=h: raise RuntimeError(p)
    OUT.mkdir(parents=True,exist_ok=True)
    if (OUT/'config.json').exists():
        if json.loads((OUT/'config.json').read_text())!=config: raise RuntimeError('Resume differs')
    else: dump(OUT/'config.json',config)
    rows=[]; tasks=[]
    for i,record in enumerate(records):
        path=OUT/'frames'/('%04d.json'%i)
        if path.exists(): rows.append(json.loads(path.read_text(encoding='utf-8')))
        else: tasks.append((i,record,truth[record['frame_key']],refs[record['frame_key']],
            stable['legacy_config'],'L_exact_batched',str(OUT)))
    with ProcessPoolExecutor(max_workers=2) as pool:
        for future in as_completed([pool.submit(worker,t) for t in tasks]):
            rows.append(future.result())
            progress=dict(state='RUNNING',total=len(records),**runner.summarize(rows))
            dump(OUT/'status.json',progress)
            if len(rows)%16==0: print(json.dumps(progress),flush=True)
    rows.sort(key=lambda r:r['frame_key'])
    with (OUT/'results.jsonl').open('w',encoding='utf-8') as handle:
        for row in rows: handle.write(json.dumps(row,allow_nan=False)+'\n')
    summary=runner.summarize(rows)
    summary.update(total=len(records),variant='L_exact_batched',
        nonidentical_frames=[r['frame_key'] for r in rows if not r['ordered_candidates_identical']],
        sources_unchanged=all(hashlib.sha256(Path(p).read_bytes()).hexdigest()==h for p,h in versions.items()),
        default_replaced=False,latency_claim=False)
    summary['passed']=len(rows)==len(records) and not summary['errors'] and not summary['nonidentical_frames'] and summary['sources_unchanged']
    dump(OUT/'summary.json',summary)
    dump(OUT/'status.json',dict(state='COMPLETE',**summary))
    print(json.dumps(summary),flush=True)
if __name__=='__main__': main()
