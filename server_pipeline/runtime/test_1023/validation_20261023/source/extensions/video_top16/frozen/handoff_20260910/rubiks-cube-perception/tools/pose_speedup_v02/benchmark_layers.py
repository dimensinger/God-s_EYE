"""Clean sequential real-inference timing; saved outputs are comparison only."""
import os
for key in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[key] = '1'
import hashlib, json, platform, sys, time, traceback
from contextlib import nullcontext
from pathlib import Path
from datetime import datetime, timezone
import cv2
import numpy as np
import scipy
from tools.pose_speedup_v01.common import ROOT, HISTORY, RUN as V1, load, dump
from tools.pose_speedup_v01.pipeline_variants import invoke
from tools.pose_speedup_v01.regression import signature
from tools.pose_speedup_v01 import geometry_cache
from tools.pose_mixed_joint.safe_execution import progress_snapshot
from tools.a192_pose_iou_validation.d4_adapter import _modules
from . import layer_geometry, layer_geometry_batched
OUT = ROOT/'artifacts/pose_speedup_v02/20260924_run001/timing_layers12_v3'
NAMES = ('R_work', 'whole_cache', 'L_exact', 'L_exact_batched')
ROUNDS = 3

def measured(record, cfg, name):
    contexts = {'whole_cache':geometry_cache.enabled, 'L_exact':layer_geometry.enabled,
                'L_exact_batched':layer_geometry_batched.enabled}
    context = contexts[name]() if name in contexts else nullcontext({})
    start = time.perf_counter()
    with context as report:
        value = invoke(record, cfg, 'R_work')
    elapsed = 1000.0*(time.perf_counter()-start)
    value.update(elapsed_ms=elapsed, geometry_counts=dict(report), variant=name)
    return value

def main():
    for scope in ('development', 'known512'):
        if not json.loads((OUT.parent/'layers'/scope/'summary.json').read_text())['passed']:
            raise RuntimeError('Layer regression incomplete: '+scope)
    if not json.loads((OUT.parent/'layers_batched/diag64/summary.json').read_text())['passed']:
        raise RuntimeError('Batched diagnostic incomplete')
    stable = json.loads((V1/'s0/stable_reference.json').read_text())
    previous = json.loads((V1/'s1/reference12_v1/timing_manifest.json').read_text())
    observations = {r['frame_key']:r for r in load(HISTORY/'p1/A11/observations.jsonl')}
    records = [observations[k] for k in previous['frames']]
    refs = {r['frame_key']:r['stages']['inference']['result']['prediction']
            for r in load(V1/'s1/r_work_development_v1/results.jsonl')}
    sources = dict(stable['source_versions'])
    paths = [Path(__file__), Path(layer_geometry.__file__), Path(geometry_cache.__file__),
             Path(layer_geometry_batched.__file__),
             ROOT/'tools/pose_speedup_v01/pipeline_variants.py',
             ROOT/'tools/pose_speedup_v01/work_count_reference.py']
    sources.update({str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths})
    for path, digest in stable['source_versions'].items():
        if hashlib.sha256(Path(path).read_bytes()).hexdigest() != digest:
            raise RuntimeError('Frozen reference changed: '+path)
    cv2.setNumThreads(1)
    config = dict(frames=previous['frames'], rounds=ROUNDS, variants=list(NAMES),
        sources=sources, python=sys.version, executable=sys.executable,
        numpy=np.__version__, scipy=scipy.__version__, opencv=cv2.__version__,
        cpu=previous['cpu'], platform=platform.platform(), math_threads=1,
        opencv_threads=cv2.getNumThreads(), cached_baseline=False, gt_loaded=False,
        dynamic_cache_lifetime='one_frame', quantiles='numpy_linear',
        scope='12 prespecified diagnostic inputs; not population p95')
    OUT.mkdir(parents=True, exist_ok=True)
    if (OUT/'config.json').exists():
        if json.loads((OUT/'config.json').read_text()) != config:
            raise RuntimeError('Resume configuration differs')
    else:
        dump(OUT/'config.json', config)
    path = OUT/'measurements.jsonl'
    rows = load(path) if path.exists() else []
    done = {(r['frame_key'], r['round'], r['variant']) for r in rows}
    if len(done) != len(rows):
        raise RuntimeError('Duplicate measurement keys')
    total = len(records)*ROUNDS*len(NAMES)
    _modules()
    warm = next(r for r in records if len(r['vertices_xy'])>=4 and r['centers_xy'])
    progress_snapshot(OUT/'status.json',dict(state='WARMING',completed=len(rows),total=total))
    for name in NAMES:
        measured(warm, stable['legacy_config'], name)
    def emit(state, **extra):
        value = dict(state=state, completed=len(rows), total=total,
            updated_utc=datetime.now(timezone.utc).isoformat(), **extra)
        progress_snapshot(OUT/'status.json', value)
        print(json.dumps(value, allow_nan=False), flush=True)
    emit('RUNNING')
    with path.open('a', encoding='utf-8') as handle:
        for repeat in range(ROUNDS):
            sequence = records if repeat%2==0 else list(reversed(records))
            for index, record in enumerate(sequence):
                offset = (index+repeat)%len(NAMES)
                for name in NAMES[offset:]+NAMES[:offset]:
                    key = (record['frame_key'], repeat, name)
                    if key in done:
                        continue
                    start = time.perf_counter()
                    try:
                        value = measured(record, stable['legacy_config'], name)
                        row = dict(frame_key=key[0], round=repeat, **value)
                        row['same_as_fixed_reference'] = (
                            signature(value['prediction']) == signature(refs[key[0]]))
                    except Exception:
                        row = dict(frame_key=key[0],round=repeat,variant=name,
                            elapsed_ms=1000*(time.perf_counter()-start),
                            error=traceback.format_exc(),same_as_fixed_reference=False)
                    handle.write(json.dumps(row, allow_nan=False)+'\n')
                    handle.flush()
                    rows.append(row); done.add(key)
                    emit('RUNNING',frame=key[0],variant=name,elapsed_ms=row['elapsed_ms'])
                    if 'error' in row:
                        emit('STOPPED_ERROR',error=row['error'])
                        raise RuntimeError('Timing interrupted; failed measurement preserved')
    summarize(rows, records, sources)

def summarize(rows, records, sources):
    lookup = {(r['frame_key'],r['round'],r['variant']):r for r in rows}
    latency = {name:dict(zip(('p50','p95','p99','max'),map(float,np.percentile(
        [r['elapsed_ms'] for r in rows if r['variant']==name],[50,95,99,100]))))
        for name in NAMES}
    ratios = {name:float(np.median([
        lookup[(r['frame_key'],j,'R_work')]['elapsed_ms']/lookup[(r['frame_key'],j,name)]['elapsed_ms']
        for r in records for j in range(ROUNDS)])) for name in NAMES[1:]}
    repeated = {}
    for record in records:
        for name in NAMES:
            sigs = {json.dumps(signature(lookup[(record['frame_key'],j,name)]['prediction']))
                    for j in range(ROUNDS)}
            if len(sigs)>1:
                repeated[record['frame_key']+':'+name] = len(sigs)
    unchanged = all(hashlib.sha256(Path(p).read_bytes()).hexdigest()==h for p,h in sources.items())
    summary = dict(frames=len(records),measurements=len(rows),rounds=ROUNDS,
        latency_ms=latency,median_paired_speed_ratio=ratios,repeat_output_changes=repeated,
        nonidentical_measurements=[dict(frame_key=r['frame_key'],round=r['round'],variant=r['variant'])
            for r in rows if not r['same_as_fixed_reference']],sources_unchanged=unchanged,
        errors=sum('error' in r for r in rows),cached_baseline=False,gt_loaded=False,
        full500_latency_measured=False,default_replaced=False,
        scope='Real complete pipeline, 12 prespecified inputs only')
    dump(OUT/'summary.json',summary)
    progress_snapshot(OUT/'status.json',dict(state='COMPLETE',**summary))
    print(json.dumps(summary,allow_nan=False),flush=True)

if __name__ == '__main__':
    main()
