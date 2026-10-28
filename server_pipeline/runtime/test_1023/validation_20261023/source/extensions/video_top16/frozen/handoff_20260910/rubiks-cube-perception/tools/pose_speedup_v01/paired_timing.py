"""Clean sequential paired full-inference timing, with judging performed later."""
import os
for name in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[name]='1'
import argparse, hashlib, json, platform, sys, time
from pathlib import Path
import cv2
import numpy as np
import scipy
from .common import ROOT,HISTORY,RUN,load,dump,status
from .pipeline_variants import invoke

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--rounds',type=int,choices=[3,5],default=3)
    args=parser.parse_args()
    check=RUN/'s2/v_j_diag64_v1/summary.json'
    if not json.loads(check.read_text())['passed']:
        raise RuntimeError('Analytic full-pipeline diagnostic accuracy not passed')
    stable=json.loads((RUN/'s0/stable_reference.json').read_text())
    old_manifest=json.loads((RUN/'s1/reference12_v1/timing_manifest.json').read_text())
    records={r['frame_key']:r for r in load(HISTORY/'p1/A11/observations.jsonl')}
    records=[records[k] for k in old_manifest['frames']]
    out=RUN/'s2/paired_pipeline12_v1';out.mkdir(parents=True,exist_ok=True)
    names=('pipeline_variants.py','work_count_reference.py','analytic_refine.py','paired_timing.py')
    versions={str(ROOT/'tools/pose_speedup_v01'/n):hashlib.sha256(
        (ROOT/'tools/pose_speedup_v01'/n).read_bytes()).hexdigest() for n in names}
    versions.update(stable['source_versions'])
    for p,h in versions.items():
        if hashlib.sha256(Path(p).read_bytes()).hexdigest()!=h: raise RuntimeError(p)
    cv2.setNumThreads(1)
    manifest=dict(frames=[r['frame_key'] for r in records],rounds=args.rounds,
        variants=['R_work','V_J'],source_versions=versions,math_threads=1,
        opencv_threads=cv2.getNumThreads(),python=sys.version,executable=sys.executable,
        numpy=np.__version__,scipy=scipy.__version__,opencv=cv2.__version__,
        cpu=old_manifest['cpu'],platform=platform.platform(),cached_baseline=False,
        gt_in_timed_region=False,visibility_cache_cleared_each_call=True,
        local_sweep_mode='count_only_max4',quantile_method='numpy_linear',
        scope='12 observation-stratified inputs; not population latency')
    if (out/'config.json').exists():
        if json.loads((out/'config.json').read_text())!=manifest: raise RuntimeError('Resume differs')
    else: dump(out/'config.json',manifest)
    path=out/'measurements.jsonl';rows=load(path) if path.exists() else []
    done={(r['frame_key'],r['round'],r['variant']) for r in rows}
    if len(done)!=len(rows): raise RuntimeError('Duplicate measurements')
    from tools.a192_pose_iou_validation.d4_adapter import _modules
    _modules();warm=next(r for r in records if len(r['vertices_xy'])>=4 and len(r['centers_xy']))
    for variant in manifest['variants']: invoke(warm,stable['legacy_config'],variant)
    status('S2','PAIRED_TIMING_RUNNING',completed=len(rows),total=24*args.rounds,
           single_process=True,cached_baseline=False)
    with path.open('a',encoding='utf-8') as handle:
        for repeat in range(args.rounds):
            sequence=records if repeat%2==0 else list(reversed(records))
            for index,record in enumerate(sequence):
                order=['R_work','V_J'] if (index+repeat)%2==0 else ['V_J','R_work']
                for variant in order:
                    key=(record['frame_key'],repeat,variant)
                    if key in done: continue
                    measured=invoke(record,stable['legacy_config'],variant)
                    row=dict(frame_key=key[0],round=repeat,variant=variant,**measured)
                    handle.write(json.dumps(row,allow_nan=False)+'\n');handle.flush()
                    rows.append(row);done.add(key)
                    dump(out/'status.json',dict(state='RUNNING',completed=len(rows),total=24*args.rounds))
                    print(json.dumps(dict(completed=len(rows),total=24*args.rounds,
                        variant=variant,frame=key[0],elapsed_ms=row['elapsed_ms'])),flush=True)
    measured={(r['frame_key'],r['round'],r['variant']):r for r in rows}
    ratios=[];work_mismatches=[];changes={}
    for record in records:
        k=record['frame_key']
        for repeat in range(args.rounds):
            a,b=(measured[(k,repeat,v)] for v in ('R_work','V_J'))
            ratios.append(a['elapsed_ms']/b['elapsed_ms'])
            sweep=lambda x:[d['generation'].get('middle_angle_sweep',{}).get('attempted',0)
                            for d in x['baseline_details']]
            if sweep(a)!=sweep(b): work_mismatches.append(dict(frame_key=k,round=repeat,
                reference_sweep=sweep(a),analytic_sweep=sweep(b)))
        for variant in ('R_work','V_J'):
            signatures={tuple(c['candidate_id'] for c in measured[(k,j,variant)]['prediction']['candidates'])
                        for j in range(args.rounds)}
            if len(signatures)>1: changes[k+':'+variant]=len(signatures)
    summary=dict(frames=12,measurements=len(rows),rounds=args.rounds,
        median_paired_speed_ratio=float(np.median(ratios)),
        latency_ms={v:dict(zip(('p50','p95','p99','max'),map(float,np.percentile(
            [r['elapsed_ms'] for r in rows if r['variant']==v],[50,95,99,100])))) for v in ('R_work','V_J')},
        sweep_work_differences=work_mismatches,repeat_output_changes=changes,
        cached_baseline=False,full500_latency_measured=False,accuracy_audit_pending=True)
    summary['sources_unchanged']=all(hashlib.sha256(Path(p).read_bytes()).hexdigest()==h
                                     for p,h in versions.items())
    dump(out/'summary.json',summary);dump(out/'status.json',dict(state='COMPLETE',**summary))
    status('S2','PAIRED_TIMING_COMPLETE_AUDIT_PENDING',summary=summary)
    print(json.dumps(summary),flush=True)
if __name__=='__main__': main()
