"""Resumable R0 500-frame paired quality replay for frozen v0.5.5 optimizer.

The 100 previously evaluated frames are reused only after their frame keys and
R0 judgments are checked. All other frames are solved afresh. Hidden GT is
passed only to the offline judge after a prediction has been produced.
"""
from __future__ import annotations

import csv
import json
import time
from pathlib import Path

import cv2
import numpy as np

from modules.v055.optimizer import solve_starts_analytic
from tools.pose_speedup_v05.baseline import (BASE, CONFIG, DATA, prepare_legacy_config,
                                           read_json, read_jsonl)
prepare_legacy_config()
from tools.pose_speedup_v041.full500 import judge_until_hit


HERE=Path(__file__).resolve().parent
ROWS=HERE/'full500_rows'
FIXED100=HERE/'fixed100_rows'


def write(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_suffix('.tmp')
    temp.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
    temp.replace(path)


def main():
    cv2.setNumThreads(1)
    observations=read_jsonl(DATA/'observations.jsonl')
    gt=read_jsonl(DATA/'hidden_gt.jsonl')
    if len(observations)!=500 or len(gt)!=500:
        raise ValueError('Expected exactly 500 observations and 500 GT rows')
    cfg=read_json(CONFIG)
    reused=fresh=0
    started=time.monotonic()
    for idx in range(500):
        output=ROWS/f'{idx:04d}.json'
        if output.exists():
            continue
        reference=read_json(BASE/'pose/B'/f'{idx:04d}.json')
        if reference['frame_key']!=observations[idx].get('frame_key') or \
           gt[idx].get('frame_key')!=reference['frame_key']:
            raise AssertionError((idx,'frame keys disagree'))
        previous=FIXED100/f'{idx:04d}.json'
        if previous.exists():
            row=read_json(previous)
            if row['frame_key']!=reference['frame_key'] or \
               bool(row['reference_top16'])!=bool(reference['judgment']['top16']):
                raise AssertionError((idx,'reused fixed100 row differs'))
            row['reused_fixed100']=True
            reused+=1
        else:
            before=time.perf_counter()
            prediction=solve_starts_analytic(observations[idx],reference['starts'],cfg)
            pose_ms=(time.perf_counter()-before)*1000.
            judgment=judge_until_hit(prediction,gt[idx])
            row=dict(frame_index=idx,frame_key=reference['frame_key'],
                     prediction=prediction,judgment=judgment,
                     reference_top16=bool(reference['judgment']['top16']),
                     new_top16=bool(judgment['top16']),solver_ms=pose_ms,
                     residual_calls=prediction['work_counts'].get('residual_calls',0),
                     jacobian_calls=prediction['work_counts'].get('jacobian_calls',0),
                     reference_residual_calls=reference['prediction']['work_counts'].get('residual_calls',0),
                     boundary_fallbacks=sum(r.get('boundary_fallbacks',0) for r in prediction.get('start_reports',[])),
                     reused_fixed100=False)
            fresh+=1
        write(output,row)
        if (idx+1)%25==0 or idx==499:
            print(f'frame {idx+1}/500, reused={reused}, new={fresh}, '
                  f'elapsed_min={(time.monotonic()-started)/60:.1f}',flush=True)
    rows=[read_json(ROWS/f'{idx:04d}.json') for idx in range(500)]
    new_hits=sum(bool(r['new_top16']) for r in rows)
    old_hits=sum(bool(r['reference_top16']) for r in rows)
    if old_hits!=411:
        raise AssertionError(('frozen R0 quality changed',old_hits))
    gained=[r['frame_index'] for r in rows if r['new_top16'] and not r['reference_top16']]
    lost=[r['frame_index'] for r in rows if r['reference_top16'] and not r['new_top16']]
    summary=dict(n=500,reference_hits=old_hits,new_hits=new_hits,gained=gained,lost=lost,
                 net_gain=new_hits-old_hits,
                 reused_fixed100=sum(bool(r['reused_fixed100']) for r in rows),
                 freshly_computed=500-sum(bool(r['reused_fixed100']) for r in rows),
                 residual_calls_total=sum(r['residual_calls'] for r in rows),
                 reference_residual_calls_total=sum(r['reference_residual_calls'] for r in rows),
                 jacobian_calls_total=sum(r['jacobian_calls'] for r in rows),
                 boundary_fallbacks_total=sum(r['boundary_fallbacks'] for r in rows),
                 cpu_timing_role='diagnostic only; no formal timing rerun')
    write(HERE/'full500_summary.json',summary)
    with (HERE/'paired_results.csv').open('w',newline='',encoding='utf-8') as stream:
        writer=csv.DictWriter(stream,fieldnames=('frame_index','frame_key','reference_top16',
                                                  'analytic_top16','classification','reused_fixed100'))
        writer.writeheader()
        for r in rows:
            classification='gained' if r['new_top16'] and not r['reference_top16'] else \
                           'lost' if r['reference_top16'] and not r['new_top16'] else 'unchanged'
            writer.writerow(dict(frame_index=r['frame_index'],frame_key=r['frame_key'],
                                 reference_top16=r['reference_top16'],
                                 analytic_top16=r['new_top16'],classification=classification,
                                 reused_fixed100=r['reused_fixed100']))
    with (HERE/'optimizer_calls.csv').open('w',newline='',encoding='utf-8') as stream:
        writer=csv.DictWriter(stream,fieldnames=('frame_index','reference_residual_calls',
                                                  'analytic_residual_calls','analytic_jacobian_calls',
                                                  'boundary_fallbacks'))
        writer.writeheader()
        for r in rows:
            writer.writerow(dict(frame_index=r['frame_index'],
                                 reference_residual_calls=r['reference_residual_calls'],
                                 analytic_residual_calls=r['residual_calls'],
                                 analytic_jacobian_calls=r['jacobian_calls'],
                                 boundary_fallbacks=r['boundary_fallbacks']))
    print(json.dumps(summary,ensure_ascii=False),flush=True)


if __name__=='__main__':main()
