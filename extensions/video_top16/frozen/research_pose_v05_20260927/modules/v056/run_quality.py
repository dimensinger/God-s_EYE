"""Resumable quality replay of the frozen starts with v0.5.6 cache revision.

The solver sees observations and the existing selected starts only. Hidden
truth is handed to the unchanged judge after each complete prediction.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np

from tools.pose_speedup_v05.baseline import (BASE, CONFIG, DATA, fixed_100,
                                            prepare_legacy_config, read_json,
                                            read_jsonl)
prepare_legacy_config()

from modules.v056.batch_pose import solve_starts_batch  # noqa: E402
from tools.pose_speedup_v041.full500 import judge_until_hit  # noqa: E402

HERE = Path(__file__).resolve().parent
SETTINGS = read_json(HERE / 'batch_solver_config_v2.json')


def write(path: Path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False), encoding='utf-8')
    temporary.replace(path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('mode', choices=('fixed100', 'full500'))
    args = parser.parse_args()
    cv2.setNumThreads(1)
    obs = read_jsonl(DATA / 'observations.jsonl')
    truths = read_jsonl(DATA / 'hidden_gt.jsonl')
    cfg = read_json(CONFIG)
    ids = fixed_100() if args.mode == 'fixed100' else tuple(range(500))
    rows_dir = HERE / f'{args.mode}_v2_rows'
    for count, idx in enumerate(ids, 1):
        path = rows_dir / f'{idx:04d}.json'
        if path.exists():
            existing = read_json(path)
            if existing.get('frame_index') != idx or existing.get('variant') != 'cache_v2':
                raise ValueError(f'Wrong old row at {path}')
            print(f'skip {count}/{len(ids)} frame={idx}', flush=True)
            continue
        reference = read_json(BASE / 'pose/B' / f'{idx:04d}.json')
        before = time.perf_counter()
        prediction = solve_starts_batch(obs[idx], reference['starts'], cfg,
                                        batch_settings=SETTINGS)
        solver_ms = (time.perf_counter() - before) * 1000.
        judgment = judge_until_hit(prediction, truths[idx])
        row = dict(variant='cache_v2',frame_index=idx,
                   frame_key=obs[idx].get('frame_key'),
                   reference_top16=bool(reference['judgment']['top16']),
                   new_top16=bool(judgment['top16']),
                   solver_ms=solver_ms,prediction=prediction,judgment=judgment)
        write(path,row)
        print(f'{count}/{len(ids)} frame={idx} '
              f'pass={row["new_top16"]} adjust={solver_ms:.1f}ms',flush=True)
    rows = [read_json(rows_dir / f'{idx:04d}.json') for idx in ids]
    times = np.array([r['solver_ms'] for r in rows])
    analytic_rows = HERE.parent / 'v055/fixed100_rows'
    summary = dict(mode=args.mode,n=len(rows),
                   reference_hits=sum(r['reference_top16'] for r in rows),
                   batch_hits=sum(r['new_top16'] for r in rows),
                   lost_vs_reference=[r['frame_index'] for r in rows if r['reference_top16'] and not r['new_top16']],
                   gained_vs_reference=[r['frame_index'] for r in rows if not r['reference_top16'] and r['new_top16']],
                   adjust_p50_ms=float(np.percentile(times,50)),
                   adjust_p95_ms=float(np.percentile(times,95)),
                   boundary_fallbacks=sum(
                       r['prediction']['stage_counts'][stage]['boundary_fallbacks']
                       for r in rows for stage in ('coarse','strict')),
                   same_starts_from= str(BASE / 'pose/B'),
                   timing_note='Diagnostic one-pass adjustment time only; not a formal warm serial speed claim')
    if args.mode == 'fixed100' and all((analytic_rows / f'{idx:04d}.json').exists() for idx in ids):
        previous = [read_json(analytic_rows / f'{idx:04d}.json') for idx in ids]
        summary['analytic_hits'] = sum(bool(r['new_top16']) for r in previous)
        summary['lost_vs_analytic'] = [idx for idx,r,p in zip(ids,rows,previous)
                                       if p['new_top16'] and not r['new_top16']]
        summary['gained_vs_analytic'] = [idx for idx,r,p in zip(ids,rows,previous)
                                         if not p['new_top16'] and r['new_top16']]
    write(HERE / f'{args.mode}_v2_summary.json',summary)
    print(json.dumps(summary,indent=2),flush=True)


if __name__ == '__main__':
    main()
