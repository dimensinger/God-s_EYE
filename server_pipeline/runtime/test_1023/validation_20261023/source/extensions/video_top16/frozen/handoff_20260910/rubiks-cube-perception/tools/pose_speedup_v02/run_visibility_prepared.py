"""Isolated C7 full-pipeline regression; frozen reference stays unchanged."""
import os
for name in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[name] = '1'
import argparse, hashlib, json, time
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed
from tools.pose_speedup_v01.common import ROOT, HISTORY, RUN as V1, load, dump
from tools.pose_speedup_v01 import pipeline_regression as runner
from tools.pose_speedup_v01.pipeline_variants import invoke
from tools.pose_speedup_v01.regression import signature
from . import layer_geometry, visibility_prepared
OUT = ROOT / 'artifacts/pose_speedup_v02/20260924_run001/visibility_prepared'
NAME = 'L_exact_visibility_prepared'


def predict(record, cfg, variant=NAME):
    started = time.perf_counter()
    with layer_geometry.enabled() as layers, visibility_prepared.enabled() as visibility:
        value = invoke(record, cfg, 'R_work')
    value.update(elapsed_ms=1000 * (time.perf_counter() - started),
                 layer_report=dict(layers), visibility_report=dict(visibility))
    value['prediction']['variant'] = NAME
    return value


def source_versions():
    stable = json.loads((V1 / 's0/stable_reference.json').read_text())
    history = json.loads((HISTORY / 'p5/frozen_balanced_solver.json').read_text())
    versions = dict(history['source_versions']); versions.update(stable['source_versions'])
    for path, value in versions.items():
        if hashlib.sha256(Path(path).read_bytes()).hexdigest() != value:
            raise RuntimeError('Frozen source changed: ' + path)
    paths = [Path(__file__), Path(layer_geometry.__file__), Path(visibility_prepared.__file__),
        ROOT / 'tools/pose_speedup_v01/pipeline_variants.py',
        ROOT / 'tools/pose_speedup_v01/work_count_reference.py',
        ROOT / 'tools/pose_speedup_v01/pipeline_regression.py',
        ROOT / 'configs/pose_speedup_v02/c7_visibility_prepared.json']
    versions.update({str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths})
    return stable, versions


def worker(task):
    previous = runner.invoke
    runner.invoke = predict
    try:
        row = runner.worker(task)
    finally:
        runner.invoke = previous
    prediction = row['stages'].get('inference', {}).get('result', {}).get('prediction')
    row['ordered_candidates_identical'] = (prediction is not None and
        signature(prediction) == signature(task[3]['prediction']))
    row['implementation'] = NAME
    dump(Path(task[-1]) / 'frames' / ('%04d.json' % task[0]), row)
    return row


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--scope', choices=['diag64', 'development', 'known512'], required=True)
    parser.add_argument('--workers', type=int, choices=[1, 2, 4, 6], default=6)
    args = parser.parse_args(); stable, versions = source_versions()
    refs = runner.reference_rows(args.scope, 'V_J')
    data = HISTORY / 'p5/confirmation512_v1' if args.scope == 'known512' else Path(
        json.loads((HISTORY / 'execution_inputs.json').read_text())['active_data'])
    records = load(HISTORY / 'p1/A11/observations.jsonl') if args.scope == 'diag64' else load(data / 'observations.jsonl')
    truth = {r['frame_key']: r for r in load(data / 'hidden_gt.jsonl')}
    out = OUT / args.scope
    if args.scope != 'diag64' and not json.loads((OUT / 'diag64/summary.json').read_text())['passed']:
        raise RuntimeError('Diagnostic regression has not passed')
    config = dict(variant=NAME, parent='L_exact', fixed_reference='R_work',
        frames=[r['frame_key'] for r in records], sources=versions, workers=args.workers,
        cached_baseline=False, independent_confirmation=False, latency_claim=False)
    if (out / 'config.json').exists():
        if json.loads((out / 'config.json').read_text()) != config:
            raise RuntimeError('Resume configuration differs')
    else:
        dump(out / 'config.json', config)
    rows = []; tasks = []
    for index, record in enumerate(records):
        path = out / 'frames' / ('%04d.json' % index)
        if path.exists():
            row = json.loads(path.read_text(encoding='utf-8'))
            if row['frame_key'] != record['frame_key']:
                raise RuntimeError('Frame mismatch')
            rows.append(row)
        else:
            tasks.append((index, record, truth[record['frame_key']], refs[record['frame_key']], stable['legacy_config'], NAME, str(out)))
    dump(out / 'status.json', dict(state='RUNNING', total=len(records), **runner.summarize(rows)))
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for future in as_completed([pool.submit(worker, t) for t in tasks]):
            rows.append(future.result())
            progress = dict(state='RUNNING', total=len(records), **runner.summarize(rows))
            dump(out / 'status.json', progress)
            if len(rows) % 16 == 0:
                print(json.dumps(progress), flush=True)
    rows.sort(key=lambda r: r['frame_key'])
    with (out / 'results.jsonl').open('w', encoding='utf-8') as handle:
        for row in rows:
            handle.write(json.dumps(row, allow_nan=False) + '\n')
    summary = runner.summarize(rows)
    differences = [r['frame_key'] for r in rows if not r['ordered_candidates_identical']]
    unchanged = all(hashlib.sha256(Path(p).read_bytes()).hexdigest() == h for p, h in versions.items())
    summary.update(total=len(records), variant=NAME, nonidentical_frames=differences,
        sources_unchanged=unchanged, latency_claim=False, default_replaced=False)
    summary['passed'] = (len(rows) == len(records) and len({r['frame_key'] for r in rows}) == len(rows)
        and not summary['errors'] and not differences and unchanged)
    dump(out / 'summary.json', summary)
    dump(out / 'status.json', dict(state='COMPLETE', **summary))
    print(json.dumps(summary), flush=True)
    if not summary['passed']:
        raise RuntimeError('C7 regression failed; do not adopt')


if __name__ == '__main__':
    main()
