"""Same-process paired R0 / analytic refinement timing on frozen 20 frames."""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import cv2

from modules.v055.optimizer import solve_starts_analytic
from tools.pose_speedup_v05.baseline import (BASE, CONFIG, DATA, TIMING_IDS, Context,
                                           prepare_legacy_config, read_json, read_jsonl,
                                           select)
prepare_legacy_config()
from tools.pose_speedup_v041.refine import solve_starts

HERE=Path(__file__).resolve().parent
ROWS=HERE/'paired20_rows'


def write(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_suffix('.tmp')
    temp.write_text(json.dumps(value,indent=2,allow_nan=False),encoding='utf-8')
    temp.replace(path)


def run(func, observation, starts, cfg):
    start=time.perf_counter()
    output=func(observation,starts,cfg)
    return (time.perf_counter()-start)*1000.,output


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--controlled',action='store_true',
                        help='Match v0.5.1 cv2 threads and independently reselect all starts')
    args=parser.parse_args()
    global ROWS
    if args.controlled:
        cv2.setNumThreads(1)
        ROWS=HERE/'paired20_rows_cv2one'
    observations=read_jsonl(DATA/'observations.jsonl')
    cfg=read_json(CONFIG)
    if args.controlled:
        context=Context()
        for idx in (0,2):
            starts,_=select(observations[idx],context)
            run(solve_starts,observations[idx],starts,cfg)
            run(solve_starts_analytic,observations[idx],starts,cfg)
    else:
        # Both paths import and execute once before any measured frame.
        warm=read_json(BASE/'pose/B'/'0017.json')['starts'][:1]
        run(solve_starts,observations[17],warm,cfg)
        run(solve_starts_analytic,observations[17],warm,cfg)
    for order,idx in enumerate(TIMING_IDS):
        path=ROWS/f'{idx:04d}.json'
        if path.exists():continue
        reference=read_json(BASE/'pose/B'/f'{idx:04d}.json')
        starts=reference['starts']
        if args.controlled:
            current,metadata=select(observations[idx],context)
            if metadata['template_ids'] != reference['selection']['template_ids']:
                raise AssertionError((idx,'template IDs differ from frozen B'))
            if len(current)!=len(starts) or any(np.max(np.abs(a-b))>1e-8 for a,b in zip(current,starts)):
                raise AssertionError((idx,'starts differ from frozen B'))
            starts=current
        functions=[('r0',solve_starts),('analytic',solve_starts_analytic)]
        if order%2:functions.reverse()
        result={}
        for name,func in functions:
            elapsed,output=run(func,observations[idx],starts,cfg)
            result[name]=dict(ms=elapsed,
                              residual_calls=output['work_counts']['residual_calls'],
                              candidates=len(output['candidates']))
        result['frame_index']=idx
        result['order_first']=functions[0][0]
        result['cv2_threads']=cv2.getNumThreads()
        result['reselected_start_ids_equal']=args.controlled
        result['difference_ms']=result['analytic']['ms']-result['r0']['ms']
        write(path,result)
        print(f'{order+1}/20 frame={idx} r0={result["r0"]["ms"]:.2f} '
              f'analytic={result["analytic"]["ms"]:.2f}',flush=True)
    rows=[read_json(ROWS/f'{idx:04d}.json') for idx in TIMING_IDS]
    old=np.array([r['r0']['ms'] for r in rows]);new=np.array([r['analytic']['ms'] for r in rows])
    summary=dict(n=len(rows),r0_p50_ms=float(np.percentile(old,50)),
                 r0_p95_ms=float(np.percentile(old,95)),
                 analytic_p50_ms=float(np.percentile(new,50)),
                 analytic_p95_ms=float(np.percentile(new,95)),
                 faster_frames=int(np.sum(new<old)),
                 paired_median_difference_ms=float(np.median(new-old)),
                 r0_residual_calls_total=sum(r['r0']['residual_calls'] for r in rows),
                 analytic_residual_calls_total=sum(r['analytic']['residual_calls'] for r in rows),
                 cv2_threads=cv2.getNumThreads(),
                 frozen_starts_reselected_and_equal=bool(args.controlled),
                 frame_differences_ms={str(r['frame_index']):r['difference_ms'] for r in rows})
    write(HERE/('paired20_summary_cv2one.json' if args.controlled else 'paired20_summary.json'),summary)
    print(summary,flush=True)


if __name__=='__main__':main()
