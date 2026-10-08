"""Resumable fixed-100 v0.5.5 replay, using frozen R0 starts.

The solver receives only observations and starts. Hidden GT is read solely by
the offline judge after a frame's prediction has been produced.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

from modules.v055.optimizer import solve_starts_analytic
from tools.pose_speedup_v05.baseline import (BASE, CONFIG, DATA, fixed_100,
                                           prepare_legacy_config, read_json, read_jsonl)
prepare_legacy_config()
from tools.pose_speedup_v041.full500 import judge_until_hit

HERE=Path(__file__).resolve().parent
ROWS=HERE/"fixed100_rows"


def write(path, value):
    path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_suffix('.tmp')
    temp.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
    temp.replace(path)


def main():
    observations=read_jsonl(DATA/"observations.jsonl")
    gt=read_jsonl(DATA/"hidden_gt.jsonl")
    cfg=read_json(CONFIG)
    ids=fixed_100()
    for n,idx in enumerate(ids,1):
        output=ROWS/f"{idx:04d}.json"
        if output.exists():
            print(f"skip {n}/100 frame {idx}",flush=True)
            continue
        reference=read_json(BASE/"pose/B"/f"{idx:04d}.json")
        starts=reference["starts"]
        before=time.perf_counter()
        prediction=solve_starts_analytic(observations[idx],starts,cfg)
        pose_ms=(time.perf_counter()-before)*1000.
        judgment=judge_until_hit(prediction,gt[idx])
        row=dict(frame_index=idx,frame_key=observations[idx].get('frame_key'),
                 prediction=prediction,judgment=judgment,
                 reference_top16=bool(reference['judgment']['top16']),
                 new_top16=bool(judgment['top16']),
                 solver_ms=pose_ms,
                 residual_calls=prediction['work_counts'].get('residual_calls',0),
                 jacobian_calls=prediction['work_counts'].get('jacobian_calls',0),
                 reference_residual_calls=reference['prediction']['work_counts'].get('residual_calls',0),
                 boundary_fallbacks=sum(r.get('boundary_fallbacks',0) for r in prediction.get('start_reports',[])))
        write(output,row)
        print(f"{n}/100 frame {idx} top16={row['new_top16']} pose_ms={pose_ms:.2f}",flush=True)
    rows=[read_json(ROWS/f"{idx:04d}.json") for idx in ids]
    values=sorted(row['solver_ms'] for row in rows)
    import numpy as np
    summary=dict(n=len(rows),reference_hits=sum(r['reference_top16'] for r in rows),
                 new_hits=sum(r['new_top16'] for r in rows),
                 lost=[r['frame_index'] for r in rows if r['reference_top16'] and not r['new_top16']],
                 gained=[r['frame_index'] for r in rows if not r['reference_top16'] and r['new_top16']],
                 pose_p50_ms=float(np.percentile(values,50)),
                 pose_p95_ms=float(np.percentile(values,95)),
                 residual_calls_total=sum(r['residual_calls'] for r in rows),
                 reference_residual_calls_total=sum(r['reference_residual_calls'] for r in rows),
                 jacobian_calls_total=sum(r['jacobian_calls'] for r in rows),
                 boundary_fallbacks_total=sum(r['boundary_fallbacks'] for r in rows))
    write(HERE/'fixed100_summary.json',summary)
    print(summary,flush=True)


if __name__=='__main__':
    main()
