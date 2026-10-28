"""Prespecified three-round paired complete-pose timing for the new C7 change."""
import os
for key in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[key] = '1'
import hashlib, json, platform, sys, time, traceback
from pathlib import Path
from datetime import datetime, timezone
import cv2
import numpy as np
from tools.pose_speedup_v01.common import ROOT, HISTORY, RUN as V1, load, dump
from tools.pose_speedup_v01.regression import signature
from . import benchmark_layers as previous
from .run_visibility_prepared import OUT, NAME, predict, source_versions
NAMES = ('R_work', 'L_exact', NAME)
TARGET = OUT / 'timing12'


def measured(record, cfg, name):
    return predict(record, cfg) if name == NAME else previous.measured(record, cfg, name)


def main():
    if not json.loads((OUT / 'diag64/summary.json').read_text())['passed']:
        raise RuntimeError('New diagnostic64 must pass before timing')
    stable, sources = source_versions()
    sources[str(Path(__file__))] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    keys = json.loads((V1 / 's1/reference12_v1/timing_manifest.json').read_text())['frames']
    obs = {r['frame_key']: r for r in load(HISTORY / 'p1/A11/observations.jsonl')}
    refs = {r['frame_key']: r['stages']['inference']['result']['prediction']
            for r in load(V1 / 's1/r_work_development_v1/results.jsonl')}
    records = [obs[k] for k in keys]; cv2.setNumThreads(1)
    config = dict(frames=keys, rounds=3, variants=NAMES, sources=sources,
        python=sys.version, executable=sys.executable, numpy=np.__version__,
        opencv=cv2.__version__, platform=platform.platform(), math_threads=1,
        opencv_threads=cv2.getNumThreads(), dynamic_cache_lifetime='one_frame',
        cached_baseline=False, gt_loaded=False, scope='12 prescribed diagnostic inputs only')
    config = json.loads(json.dumps(config))
    if (TARGET / 'config.json').exists():
        if json.loads((TARGET / 'config.json').read_text()) != config:
            raise RuntimeError('Timing configuration changed')
    else:
        dump(TARGET / 'config.json', config)
    path = TARGET / 'measurements.jsonl'; rows = load(path) if path.exists() else []
    done = {(r['frame_key'], r['round'], r['variant']) for r in rows}
    if len(done) != len(rows):
        raise RuntimeError('Duplicate timed outputs')
    if any('error' in r or not r['same_as_reference'] for r in rows):
        raise RuntimeError('Prior failed measurement must be reviewed, not replaced')
    warm = next(r for r in records if len(r['vertices_xy']) >= 4 and r['centers_xy'])
    dump(TARGET / 'status.json', dict(state='WARMING', completed=len(rows), total=108))
    if len(rows) < 108:
        for name in NAMES:
            measured(warm, stable['legacy_config'], name)
    with path.open('a', encoding='utf-8') as handle:
        for repeat in range(3):
            sequence = records if repeat % 2 == 0 else list(reversed(records))
            for index, record in enumerate(sequence):
                offset = (index + repeat) % len(NAMES)
                for name in NAMES[offset:] + NAMES[:offset]:
                    key = (record['frame_key'], repeat, name)
                    if key in done:
                        continue
                    try:
                        value = measured(record, stable['legacy_config'], name)
                        row = dict(**value, round=repeat, frame_key=key[0])
                        row['variant'] = name
                        row['same_as_reference'] = signature(value['prediction']) == signature(refs[key[0]])
                    except Exception:
                        row = dict(frame_key=key[0], round=repeat, variant=name,
                                   error=traceback.format_exc(), same_as_reference=False)
                    handle.write(json.dumps(row, allow_nan=False) + '\n'); handle.flush()
                    rows.append(row); done.add(key)
                    progress = dict(state='RUNNING', completed=len(rows), total=108,
                        frame=key[0], variant=name, elapsed_ms=row.get('elapsed_ms'),
                        updated_utc=datetime.now(timezone.utc).isoformat())
                    dump(TARGET / 'status.json', progress)
                    print(json.dumps(progress), flush=True)
                    if not row['same_as_reference']:
                        dump(TARGET / 'failure.json', row)
                        raise RuntimeError('Different or failed output preserved; timing stopped')
    summarize(rows, sources)


def summarize(rows, sources):
    lookup = {(r['frame_key'], r['round'], r['variant']): r for r in rows}
    if len(rows) != 108 or len(lookup) != 108:
        raise RuntimeError('Incomplete paired timing')
    timing = {name: dict(zip(('p50', 'p95', 'p99', 'max'), map(float, np.percentile(
        [r['elapsed_ms'] for r in rows if r['variant'] == name], [50, 95, 99, 100])))) for name in NAMES}
    per_round = {name: [float(np.percentile([r['elapsed_ms'] for r in rows
        if r['variant'] == name and r['round'] == j], 95)) for j in range(3)] for name in NAMES}
    ratios = {parent: float(np.median([lookup[(r['frame_key'], r['round'], parent)]['elapsed_ms'] /
        r['elapsed_ms'] for r in rows if r['variant'] == NAME])) for parent in NAMES[:2]}
    unchanged = all(hashlib.sha256(Path(p).read_bytes()).hexdigest() == h for p, h in sources.items())
    summary = dict(frames=12, rounds=3, measurements=108, latency_ms=timing,
        per_round_p95_ms=per_round, median_paired_speed_ratio=ratios,
        outputs_identical=all(r['same_as_reference'] for r in rows), sources_unchanged=unchanged,
        GT_loaded=False, cached_baseline=False, full500_latency_measured=False,
        default_replaced=False, population_latency_claim=False)
    dump(TARGET / 'summary.json', summary)
    dump(TARGET / 'status.json', dict(state='COMPLETE', **summary))
    print(json.dumps(summary), flush=True)
    if not unchanged:
        raise RuntimeError('Registered sources changed')


if __name__ == '__main__':
    main()
