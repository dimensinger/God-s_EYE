"""冻结上一版候选算法，以每片IoU重新验收；不按GT调整求解参数。"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict
import json
from pathlib import Path
import time

import numpy as np

from benchmark_cube_pnp_noisy_candidates import prepare_observation
from cube_pnp_noisy_candidates import solve_noisy_candidates
from facelet_overlap_criterion import FaceletOverlapCriterion, OverlapConfig


def run_one(job):
    index, seed, rho, regime = job
    case, clean, noisy, sigma, scale = prepare_observation(index, seed, rho, regime)
    started = time.perf_counter()
    candidates, stats = solve_noisy_candidates(noisy[:4], noisy[4:], case['K'], sigma)
    solve_seconds = time.perf_counter()-started
    started = time.perf_counter()
    criterion = FaceletOverlapCriterion(case['parameters'], case['assignment'], case['center'], case['K'])
    self_score = criterion.evaluate(case['parameters'])
    if len(criterion.eligible) and self_score['min_iou'] < .99999:
        raise AssertionError('GT自重叠校验失败')
    scores = [criterion.evaluate(c.parameters) for c in candidates]
    best_index = max(range(len(scores)), key=lambda j: (
        scores[j]['min_iou'] if scores[j]['min_iou'] is not None else -1,
        scores[j]['mean_iou'] if scores[j]['mean_iou'] is not None else -1), default=None)
    best = scores[best_index] if best_index is not None else None
    top = scores[0] if scores else None
    passed_indices = [i for i, s in enumerate(scores) if s['passed']]
    return dict(index=index, seed=seed, rho=rho, regime=regime, sigma_px=sigma, scale_px=scale,
                angles_gt=case['angles'], parameters_gt=case['parameters'].tolist(), K=case['K'].tolist(),
                input_pixels=noisy.tolist(), clean_pixels=clean.tolist(),
                criterion=criterion.metadata(), candidate_count=len(candidates),
                evaluable=bool(len(criterion.eligible)), gt_self_pass=self_score['passed'],
                set_pass=bool(passed_indices), top1_pass=bool(top and top['passed']),
                passing_candidates=len(passed_indices), first_passing_rank=(passed_indices[0]+1) if passed_indices else None,
                best_index=best_index, best=best, top1=top,
                best_parameters=candidates[best_index].parameters.tolist() if best is not None else None,
                top1_parameters=candidates[0].parameters.tolist() if candidates else None,
                solver_axis_status=stats['axis_status'], solve_seconds=solve_seconds,
                evaluation_seconds=time.perf_counter()-started)


def aggregate(rows):
    groups = []
    for regime, rho in sorted({(r['regime'], r['rho']) for r in rows}):
        group = [r for r in rows if r['regime'] == regime and r['rho'] == rho]
        eligible = [r for r in group if r['evaluable']]
        values = [r['best']['min_iou'] for r in eligible if r['best']]
        groups.append(dict(regime=regime, rho=rho, n=len(group), evaluable=len(eligible),
            set_pass=sum(r['set_pass'] for r in eligible), top1_pass=sum(r['top1_pass'] for r in eligible),
            best_min_iou_min=min(values, default=None),
            best_min_iou_median=float(np.median(values)) if values else None,
            eligible_count_range=[min(r['criterion']['eligible_count'] for r in group),
                                  max(r['criterion']['eligible_count'] for r in group)],
            solve_seconds_median=float(np.median([r['solve_seconds'] for r in group])),
            evaluation_seconds_median=float(np.median([r['evaluation_seconds'] for r in group]))))
    return groups


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--start', type=int, default=120)
    parser.add_argument('--cases', type=int, default=24)
    parser.add_argument('--seeds', default='11,12')
    parser.add_argument('--rhos', default='0,0.002,0.008,0.016')
    parser.add_argument('--regimes', default='full')
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--output', type=Path, default=Path(__file__).parent/'output'/'facelet_overlap')
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    jobs = [(i, seed, rho, regime) for regime in args.regimes.split(',')
            for i in range(args.start, args.start+args.cases)
            for seed in map(int, args.seeds.split(',')) for rho in map(float, args.rhos.split(','))]
    rows = []
    with (args.output/'records.jsonl').open('w') as stream, ProcessPoolExecutor(args.workers) as pool:
        futures = [pool.submit(run_one, job) for job in jobs]
        for future in as_completed(futures):
            row = future.result(); rows.append(row)
            stream.write(json.dumps(row)+'\n'); stream.flush()
            print(len(rows), '/', len(jobs), row['index'], row['rho'], row['regime'],
                  row['set_pass'], row['best']['min_iou'] if row['best'] else None, flush=True)
    summary = dict(protocol='facelet-overlap-v1', solver='cube_pnp_noisy_candidates-v3 unchanged',
                   config=asdict(OverlapConfig()),
                   options={k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
                   groups=aggregate(rows),
                   failures=[dict(index=r['index'], seed=r['seed'], rho=r['rho'], regime=r['regime'],
                                  min_iou=r['best']['min_iou'] if r['best'] else None)
                             for r in rows if not r['set_pass']])
    (args.output/'summary.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
    print(json.dumps(summary['groups'], indent=2))


if __name__ == '__main__':
    main()
