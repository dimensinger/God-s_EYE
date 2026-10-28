"""Three-round warm serial timing for the v0.5.3 indexed selector."""
from __future__ import annotations

import csv
import json
import os
import platform
import time
from pathlib import Path

for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[key]='1'

import cv2
import numpy as np

from .baseline import DATA,LIBRARY,TIMING_IDS,Context,prepare_legacy_config,read_jsonl,refine
from .lookup_v053 import ReverseLookupIndex,select_B_indexed

OUT=Path(__file__).resolve().parents[2]/'artifacts/v0.5.3/run001'


def main():
    prepare_legacy_config();cv2.setNumThreads(1)
    observations=read_jsonl(DATA/'observations.jsonl')
    index=ReverseLookupIndex(LIBRARY)
    context=Context()
    for i in (0,2):
        starts,_=select_B_indexed(observations[i],index)
        refine(observations[i],starts,context)
    path=OUT/'timing_indexed.csv';OUT.mkdir(parents=True,exist_ok=True)
    fields=('round','frame_index','query_ms','select_ms','refine_ms','total_ms','starts','candidates')
    done=set()
    if path.exists():
        with path.open(newline='',encoding='utf-8') as stream:
            done={(int(r['round']),int(r['frame_index'])) for r in csv.DictReader(stream)}
    with path.open('a',newline='',encoding='utf-8') as stream:
        writer=csv.DictWriter(stream,fieldnames=fields)
        if not done:writer.writeheader();stream.flush()
        for round_number in range(1,4):
            for i in TIMING_IDS:
                if (round_number,i) in done:continue
                start=time.perf_counter()
                starts,selection=select_B_indexed(observations[i],index)
                after_select=time.perf_counter()
                prediction=refine(observations[i],starts,context)
                stop=time.perf_counter()
                assert selection['scan_items']==294912
                writer.writerow(dict(round=round_number,frame_index=i,
                    query_ms=selection['lookup_stats']['query_ms'],
                    select_ms=(after_select-start)*1000,
                    refine_ms=(stop-after_select)*1000,
                    total_ms=(stop-start)*1000,
                    starts=len(starts),candidates=len(prediction['candidates'])))
                stream.flush()
                print(f'INDEXED round={round_number} frame={i} ms={(stop-start)*1000:.2f}',flush=True)
    with path.open(newline='',encoding='utf-8') as stream:rows=list(csv.DictReader(stream))
    assert len(rows)==60
    by_round={}
    for r in range(1,4):
        part=[x for x in rows if int(x['round'])==r]
        by_round[r]={name:dict(p50_ms=float(np.percentile([float(x[name]) for x in part],50)),
                              p95_ms=float(np.percentile([float(x[name]) for x in part],95)),
                              max_ms=max(float(x[name]) for x in part))
                     for name in ('query_ms','select_ms','refine_ms','total_ms')}
    report=dict(version='0.5.3',library=str(LIBRARY),index_build_ms=index.startup_ms,
                index_stats=index.index_stats,
                environment=dict(platform=platform.platform(),processor=platform.processor(),
                                 python=platform.python_version(),cv2_threads=cv2.getNumThreads(),
                                 thread_variables={x:os.environ[x] for x in
                                     ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS')}),
                frame_indices=list(TIMING_IDS),runs=3,per_round=by_round,
                note='Single-process warm serial. Input file read, index build and GT judging excluded from per-frame time.')
    (OUT/'timing_indexed_summary.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    print(json.dumps(by_round,indent=2),flush=True)

if __name__=='__main__':main()
