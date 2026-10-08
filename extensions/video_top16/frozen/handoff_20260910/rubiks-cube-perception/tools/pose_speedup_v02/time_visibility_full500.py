"""Full development population: fixed R_work versus verified C7, sequential."""
import os
for key in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[key] = '1'
import hashlib, json, sys, time, traceback
from pathlib import Path
from datetime import datetime, timezone
import cv2
import numpy as np
from tools.pose_speedup_v01.common import ROOT, HISTORY, RUN as V1, load, dump
from tools.pose_speedup_v01.regression import signature
from .run_visibility_prepared import OUT, NAME, source_versions
from .time_visibility_prepared import measured
TARGET = OUT / 'timing500'
NAMES = ('R_work', NAME)


def main():
    for scope in ('development', 'known512'):
        if not json.loads((OUT / scope / 'summary.json').read_text())['passed']:
            raise RuntimeError('Complete C7 correctness checks before population timing')
    if not json.loads((OUT / 'timing12/output_audit.json').read_text())['passed']:
        raise RuntimeError('Diagnostic timing audit has not passed')
    stable, sources = source_versions()
    sources[str(Path(__file__))] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    for name in ('time_visibility_prepared.py', 'benchmark_layers.py'):
        p = Path(__file__).with_name(name)
        sources[str(p)] = hashlib.sha256(p.read_bytes()).hexdigest()
    data = Path(json.loads((HISTORY / 'execution_inputs.json').read_text())['active_data'])
    records = load(data / 'observations.jsonl')
    if len(records) != 500 or len({r['frame_key'] for r in records}) != 500:
        raise RuntimeError('Unexpected development population')
    refs = {r['frame_key']: r['stages']['inference']['result']['prediction']
            for r in load(V1 / 's1/r_work_development_v1/results.jsonl')}
    config = dict(frames=[r['frame_key'] for r in records], variants=list(NAMES),
        sources=sources, input_digest=hashlib.sha256((data / 'observations.jsonl').read_bytes()).hexdigest(),
        rounds=1, math_threads=1, opencv_threads=1, cached_baseline=False,
        GT_loaded=False, dynamic_cache_lifetime='one_frame', alternating_order=True,
        scope='All 500 development inputs, actual complete pose invocations')
    if (TARGET / 'config.json').exists():
        if json.loads((TARGET / 'config.json').read_text()) != config:
            raise RuntimeError('Population timing configuration changed')
    else:
        dump(TARGET / 'config.json', config)
    path = TARGET / 'measurements.jsonl'; rows = load(path) if path.exists() else []
    done = {(r['frame_key'], r['variant']) for r in rows}
    if len(done) != len(rows) or any(not r['same_as_reference'] for r in rows):
        raise RuntimeError('Duplicate or failed prior measurement: preserve for review')
    cv2.setNumThreads(1); session = datetime.now(timezone.utc).isoformat()
    dump(TARGET / 'status.json', dict(state='WARMING', completed=len(rows), total=1000))
    warm = next(r for r in records if len(r['vertices_xy']) >= 4 and r['centers_xy'])
    if len(rows) < 1000:
        for name in NAMES:
            measured(warm, stable['legacy_config'], name)
    with path.open('a', encoding='utf-8') as handle:
        for index, record in enumerate(records):
            for name in NAMES if index % 2 == 0 else NAMES[::-1]:
                key = (record['frame_key'], name)
                if key in done:
                    continue
                try:
                    cpu_start = time.process_time()
                    value = measured(record, stable['legacy_config'], name)
                    cpu_ms = 1000 * (time.process_time() - cpu_start)
                    row = dict(**value, frame_key=key[0], session=session, process_cpu_ms=cpu_ms)
                    row['wall_to_cpu_ratio'] = value['elapsed_ms'] / cpu_ms if cpu_ms > 0 else None
                    row['variant'] = name
                    row['same_as_reference'] = signature(row['prediction']) == signature(refs[key[0]])
                except Exception:
                    row = dict(frame_key=key[0], variant=name, session=session,
                        same_as_reference=False, error=traceback.format_exc())
                handle.write(json.dumps(row, allow_nan=False) + '\n'); handle.flush()
                rows.append(row); done.add(key)
                progress = dict(state='RUNNING', completed=len(rows), total=1000,
                    frame=key[0], variant=name, elapsed_ms=row.get('elapsed_ms'))
                dump(TARGET / 'status.json', progress)
                if len(rows) % 20 == 0:
                    print(json.dumps(progress), flush=True)
                if not row['same_as_reference']:
                    dump(TARGET / 'failure.json', row)
                    raise RuntimeError('Failed or different output retained; no replacement')
    lookup = {(r['frame_key'], r['variant']): r for r in rows}
    if len(rows) != 1000 or len(lookup) != 1000:
        raise RuntimeError('Incomplete full population timing')
    latency = {name: dict(zip(('p50', 'p95', 'p99', 'max'), map(float, np.percentile(
        [r['elapsed_ms'] for r in rows if r['variant'] == name], [50, 95, 99, 100])))) for name in NAMES}
    ratios = [lookup[(r['frame_key'], 'R_work')]['elapsed_ms'] /
              lookup[(r['frame_key'], NAME)]['elapsed_ms'] for r in records]
    unchanged = all(hashlib.sha256(Path(p).read_bytes()).hexdigest() == h for p, h in sources.items())
    summary = dict(frames=500, measurements=1000, rounds=1, latency_ms=latency,
        median_paired_speed_ratio=float(np.median(ratios)),
        p95_reduction_percent=100 * (1 - latency[NAME]['p95'] / latency['R_work']['p95']),
        sources_unchanged=unchanged, outputs_identical=all(r['same_as_reference'] for r in rows),
        sessions=sorted({r['session'] for r in rows}), full500_latency_measured=True,
        GT_loaded=False, cached_baseline=False, default_replaced=False,
        includes_neural_network=False, independent_confirmation=False)
    dump(TARGET / 'summary.json', summary)
    dump(TARGET / 'status.json', dict(state='COMPLETE', **summary))
    print(json.dumps(summary), flush=True)
    if not unchanged:
        raise RuntimeError('Sources changed during full timing')


if __name__ == '__main__':
    main()
