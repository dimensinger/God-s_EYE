"""Resumable, same-process v0.5.5/v0.5.6 comparison on frozen 20 starts."""
from __future__ import annotations

import json
import time
import argparse
from pathlib import Path

import cv2
import numpy as np

from tools.pose_speedup_v05.baseline import (BASE, CONFIG, DATA, TIMING_IDS,
                                            prepare_legacy_config, read_json,
                                            read_jsonl)

prepare_legacy_config()

from modules.v055.optimizer import solve_starts_analytic  # noqa: E402
from modules.v056.batch_pose import solve_starts_batch  # noqa: E402
from tools.pose_speedup_v041.full500 import judge_until_hit  # noqa: E402

HERE = Path(__file__).resolve().parent
ROWS = HERE / 'paired20_rows'


def write(path: Path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False), encoding='utf-8')
    temporary.replace(path)


def call(func, obs, starts, cfg):
    before = time.perf_counter()
    prediction = func(obs, starts, cfg)
    return (time.perf_counter() - before) * 1000., prediction


def parameters(c):
    return np.r_[c['rvec'], c['tvec'],
                 np.radians([c['theta1_deg'], c['theta2_deg']])]


def refined_by_parent(prediction):
    return {c['parent_index']: c for c in prediction['candidates']
            if c['source'].endswith('_refined')}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--cached', action='store_true',
                        help='Use the second and final geometry-cache variant')
    args = parser.parse_args()
    rows_dir = HERE / ('paired20_v2_rows' if args.cached else 'paired20_rows')
    batch_settings = (read_json(HERE / 'batch_solver_config_v2.json')
                      if args.cached else None)
    batch_method = (lambda observation, starts, config: solve_starts_batch(
        observation, starts, config, batch_settings=batch_settings))
    cv2.setNumThreads(1)
    observations = read_jsonl(DATA / 'observations.jsonl')
    truths = read_jsonl(DATA / 'hidden_gt.jsonl')
    cfg = read_json(CONFIG)
    warm = read_json(BASE / 'pose/B/0017.json')['starts'][:1]
    call(batch_method, observations[17], warm, cfg)
    call(solve_starts_analytic, observations[17], warm, cfg)
    for order, idx in enumerate(TIMING_IDS):
        target = rows_dir / f'{idx:04d}.json'
        if target.exists():
            print(f'skip {order+1}/20 frame={idx}', flush=True)
            continue
        reference = read_json(BASE / 'pose/B' / f'{idx:04d}.json')
        starts = reference['starts']
        methods = [('analytic', solve_starts_analytic),
                   ('batch', batch_method)]
        if order % 2:
            methods.reverse()
        result = {}
        for label, method in methods:
            elapsed, prediction = call(method, observations[idx], starts, cfg)
            judgment = judge_until_hit(prediction, truths[idx])
            result[label] = dict(ms=elapsed, prediction=prediction,
                                 top16=bool(judgment['top16']),
                                 candidate_count=len(prediction['candidates']))
        old, new = result['analytic']['prediction'], result['batch']['prediction']
        old_refined = refined_by_parent(old)
        new_refined = refined_by_parent(new)
        paired = []
        for parent in range(min(len(starts), 16)):
            a = old['start_reports'][parent]
            b = new['start_reports'][parent]
            old_candidate, new_candidate = old_refined.get(parent), new_refined.get(parent)
            paired.append(dict(parent=parent,
                               analytic_support=a.get('support', 0),
                               batch_support=b.get('support', 0),
                               analytic_score=a.get('score'),
                               batch_score=b.get('score'),
                               final_parameter_max_difference=(
                                   float(np.max(np.abs(parameters(old_candidate) -
                                                       parameters(new_candidate))))
                                   if old_candidate and new_candidate else None)))
        row=dict(frame_index=idx, frame_key=observations[idx].get('frame_key'),
                 reference_top16=bool(reference['judgment']['top16']),
                 analytic_top16=result['analytic']['top16'],
                 batch_top16=result['batch']['top16'],
                 analytic_ms=result['analytic']['ms'], batch_ms=result['batch']['ms'],
                 order_first=methods[0][0], candidate_counts=dict(
                     analytic=result['analytic']['candidate_count'],
                     batch=result['batch']['candidate_count']),
                 paired_starts=paired,
                 batch_stage_counts=new['stage_counts'],
                 batch_prediction=new)
        write(target,row)
        print(f'{order+1}/20 frame={idx} v055={row["analytic_ms"]:.1f}ms '
              f'v056={row["batch_ms"]:.1f}ms pass={row["analytic_top16"]}/'
              f'{row["batch_top16"]}',flush=True)
    rows = [read_json(rows_dir / f'{idx:04d}.json') for idx in TIMING_IDS]
    old = np.array([row['analytic_ms'] for row in rows])
    new = np.array([row['batch_ms'] for row in rows])
    delta = new - old
    summary = dict(n=len(rows),r0_hits=sum(row['reference_top16'] for row in rows),
                   analytic_hits=sum(row['analytic_top16'] for row in rows),
                   batch_hits=sum(row['batch_top16'] for row in rows),
                   lost_vs_analytic=[r['frame_index'] for r in rows if r['analytic_top16'] and not r['batch_top16']],
                   gained_vs_analytic=[r['frame_index'] for r in rows if not r['analytic_top16'] and r['batch_top16']],
                   analytic_p50_ms=float(np.percentile(old,50)),
                   analytic_p95_ms=float(np.percentile(old,95)),
                   batch_p50_ms=float(np.percentile(new,50)),
                   batch_p95_ms=float(np.percentile(new,95)),
                   batch_faster_frames=int(np.sum(new<old)),
                   paired_median_difference_ms=float(np.median(delta)),
                   max_support_changes=sum(sum(a['analytic_support'] != a['batch_support']
                                               for a in r['paired_starts']) for r in rows),
                   batch_boundary_fallbacks=sum(
                       r['batch_stage_counts'][stage]['boundary_fallbacks']
                       for r in rows for stage in ('coarse','strict')))
    write(HERE / ('paired20_v2_summary.json' if args.cached else 'paired20_summary.json'),summary)
    print(json.dumps(summary,indent=2),flush=True)


if __name__=='__main__':
    main()
