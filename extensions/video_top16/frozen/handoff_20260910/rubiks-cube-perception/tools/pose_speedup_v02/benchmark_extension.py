"""One predeclared extension from three to five rounds; original results retained."""
import os
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'): os.environ[key]='1'
import hashlib,json,time
from pathlib import Path
import cv2
import numpy as np
from tools.pose_speedup_v01.common import ROOT,HISTORY,RUN as V1,load,dump
from tools.pose_speedup_v01.regression import signature
from tools.pose_mixed_joint.safe_execution import progress_snapshot
from . import benchmark_layers as base
OUT=base.OUT/'extension_to5'

def main():
    if not json.loads((base.OUT/'output_audit.json').read_text())['passed']:
        raise RuntimeError('Three-round output audit must pass first')
    parent=json.loads((base.OUT/'config.json').read_text())
    stable=json.loads((V1/'s0/stable_reference.json').read_text())
    sources=dict(parent['sources'])
    sources[str(Path(__file__))]=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    for p,h in sources.items():
        if hashlib.sha256(Path(p).read_bytes()).hexdigest()!=h: raise RuntimeError(p)
    obs={r['frame_key']:r for r in load(HISTORY/'p1/A11/observations.jsonl')}
    records=[obs[k] for k in parent['frames']]
    refs={r['frame_key']:r['stages']['inference']['result']['prediction']
        for r in load(V1/'s1/r_work_development_v1/results.jsonl')}
    OUT.mkdir(parents=True,exist_ok=True)
    config=dict(parent=str(base.OUT),sources=sources,frames=parent['frames'],
        variants=list(base.NAMES),added_rounds=[3,4],total_rounds=5,
        reason='Resolve inconsistent p95 ordering between layer implementations',
        no_parameter_changes=True,cached_baseline=False,GT_loaded=False)
    if (OUT/'config.json').exists():
        if json.loads((OUT/'config.json').read_text())!=config: raise RuntimeError('Resume differs')
    else: dump(OUT/'config.json',config)
    path=OUT/'measurements.jsonl';rows=load(path) if path.exists() else []
    done={(r['frame_key'],r['round'],r['variant']) for r in rows}
    if len(done)!=len(rows): raise RuntimeError('Duplicate extension records')
    cv2.setNumThreads(1)
    warm=next(r for r in records if len(r['vertices_xy'])>=4 and r['centers_xy'])
    progress_snapshot(OUT/'status.json',dict(state='WARMING',completed=len(rows),total=96))
    for name in base.NAMES: base.measured(warm,stable['legacy_config'],name)
    with path.open('a',encoding='utf-8') as handle:
        for repeat in (3,4):
            sequence=records if repeat%2==0 else list(reversed(records))
            for index,record in enumerate(sequence):
                offset=(index+repeat)%len(base.NAMES)
                for name in base.NAMES[offset:]+base.NAMES[:offset]:
                    key=(record['frame_key'],repeat,name)
                    if key in done: continue
                    value=base.measured(record,stable['legacy_config'],name)
                    row=dict(frame_key=key[0],round=repeat,**value)
                    row['same_as_fixed_reference']=signature(value['prediction'])==signature(refs[key[0]])
                    handle.write(json.dumps(row,allow_nan=False)+'\n');handle.flush()
                    rows.append(row);done.add(key)
                    progress=dict(state='RUNNING',completed=len(rows),total=96,
                        frame=key[0],round=repeat,variant=name,elapsed_ms=value['elapsed_ms'])
                    progress_snapshot(OUT/'status.json',progress)
                    print(json.dumps(progress),flush=True)
    all_rows=load(base.OUT/'measurements.jsonl')+rows
    lookup={(r['frame_key'],r['round'],r['variant']):r for r in all_rows}
    if len(lookup)!=240 or len(all_rows)!=240: raise RuntimeError('Incomplete five-round data')
    timing={name:dict(zip(('p50','p95','p99','max'),map(float,np.percentile(
        [r['elapsed_ms'] for r in all_rows if r['variant']==name],[50,95,99,100]))))
        for name in base.NAMES}
    ratios={name:float(np.median([lookup[(r['frame_key'],j,'R_work')]['elapsed_ms']/
        lookup[(r['frame_key'],j,name)]['elapsed_ms'] for r in records for j in range(5)]))
        for name in base.NAMES[1:]}
    rounds={name:[float(np.percentile([r['elapsed_ms'] for r in all_rows
        if r['variant']==name and r['round']==j],95)) for j in range(5)] for name in base.NAMES}
    parent_ratio=float(np.median([lookup[(r['frame_key'],j,'L_exact')]['elapsed_ms']/
        lookup[(r['frame_key'],j,'L_exact_batched')]['elapsed_ms'] for r in records for j in range(5)]))
    different=[dict(frame_key=r['frame_key'],round=r['round'],variant=r['variant'])
               for r in all_rows if not r['same_as_fixed_reference']]
    unchanged=all(hashlib.sha256(Path(p).read_bytes()).hexdigest()==h for p,h in sources.items())
    summary=dict(frames=12,rounds=5,measurements=240,latency_ms=timing,
        median_paired_speed_ratio=ratios,batched_vs_layer_median_pair_ratio=parent_ratio,
        per_round_p95_ms=rounds,nonidentical_measurements=different,sources_unchanged=unchanged,
        default_replaced=False,GT_loaded=False,cached_baseline=False,
        full500_latency_measured=False,one_permitted_extension_completed=True)
    dump(OUT/'summary.json',summary)
    progress_snapshot(OUT/'status.json',dict(state='COMPLETE',**summary))
    print(json.dumps(summary,allow_nan=False),flush=True)

if __name__=='__main__':
    try:
        main()
    except Exception:
        import traceback
        progress_snapshot(OUT/'failure.json',dict(state='FAILED',error=traceback.format_exc(),
            note='Completed measurement rows retained; no failed sample substituted'))
        raise
