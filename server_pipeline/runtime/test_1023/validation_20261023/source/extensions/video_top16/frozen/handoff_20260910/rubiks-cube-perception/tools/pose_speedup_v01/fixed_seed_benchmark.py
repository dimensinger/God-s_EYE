"""S2 local-kernel comparison. Not a complete-pipeline speed benchmark."""
import os
for name in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'): os.environ[name]='1'
import hashlib
import json
import time
import cv2
import numpy as np
from .common import HISTORY,RUN,load,dump,status
from .surface_guard import SurfaceGuard
from .analytic_refine import enabled
from tools.pose_mixed_joint.candidate_helpers import state
from tools.pose_mixed_joint.geometry_adapter import geometry
from tools.pose_mixed_joint.judge_cache import MemoJudge
from tools.pose_joint_error.run_p3_baseline import sub_observation
from tools.a192_pose_iou_validation import robust_d4_refine as original
from tools.a192_pose_iou_validation.candidate_visibility import ACTIVE_IMAGE,_cached
from tools.top64_uniform_error import solver

def candidate(result):
    q=result.q
    return dict(rank=1,candidate_id=hashlib.sha1(q.tobytes()).hexdigest()[:16],
        rvec=q[:3].tolist(),tvec=q[3:6].tolist(),axis='z',
        theta1_deg=float(np.degrees(q[6])),theta2_deg=float(np.degrees(q[7])))

def main():
    assert json.loads((RUN/'s2/jacobian_checks.json').read_text())['passed']
    cv2.setNumThreads(1);g=geometry()
    out=RUN/'s2/fixed_seed_v1';out.mkdir(parents=True,exist_ok=False)
    manifest=json.loads((RUN/'s1/reference12_v1/timing_manifest.json').read_text())
    observations={r['frame_key']:r for r in load(HISTORY/'p1/A11/observations.jsonl')}
    truth={r['frame_key']:r for r in load(HISTORY/'p1/A11/hidden_gt.jsonl')}
    pools={r['frame_key']:r for r in load(HISTORY/'p1/baseline/results.jsonl') if r['condition']=='A11'}
    cases=[]
    for key in manifest['frames']:
        guard=SurfaceGuard()
        choices=[c for c in pools[key]['retained_pool'] if c['source']=='D4/original' and guard.valid(c,'benchmark_seed')]
        if not choices: continue
        for index in sorted(set([0,len(choices)//2])):
            cases.append(dict(frame_key=key,pool_index=index,candidate=choices[index]))
    dump(out/'input_manifest.json',dict(cases=cases,rounds=3,
        selection='first and middle legal D4 item per preselected timing frame; no GT criterion',
        variant='analytic derivative only; unchanged original residual and optimizer settings'))
    judges={};rows=[]
    settings=dict(vertex_sigma=3.,center_sigma=3.,saturation_radius_px=3.,correct_radius_px=5.,
                  max_outer=3,max_nfev=20,periodic_angles=True)
    warm=cases[0];sub=sub_observation(observations[warm['frame_key']],observations[warm['frame_key']]['observed_rois'][0])
    token=ACTIVE_IMAGE.set(tuple(sub['image_size']))
    try: original.refine_state(state(warm['candidate']),sub['vertices_xy'],sub['centers_xy'],np.asarray(sub['K']),g,**settings)
    finally: ACTIVE_IMAGE.reset(token)
    status('S2','FIXED_START_KERNEL_COMPARISON_RUNNING',cases=len(cases),rounds=3,full_pipeline=False)
    with (out/'measurements.jsonl').open('w',encoding='utf-8') as handle:
        for repeat in range(3):
            for index,case in enumerate(cases):
                key=case['frame_key'];record=observations[key]
                sub=sub_observation(record,record['observed_rois'][0])
                args=(state(case['candidate']),sub['vertices_xy'],sub['centers_xy'],np.asarray(sub['K']),g)
                order=('reference','analytic') if (repeat+index)%2==0 else ('analytic','reference')
                for method in order:
                    _cached.cache_clear();token=ACTIVE_IMAGE.set(tuple(sub['image_size']))
                    try:
                        if method=='analytic':
                            with enabled():
                                start=time.perf_counter();result=solver.refine_state(*args,**settings)
                                elapsed=1000.*(time.perf_counter()-start)
                        else:
                            start=time.perf_counter();result=original.refine_state(*args,**settings)
                            elapsed=1000.*(time.perf_counter()-start)
                    finally: ACTIVE_IMAGE.reset(token)
                    output=candidate(result);legal=SurfaceGuard().valid(output,'benchmark_output')
                    if key not in judges: judges[key]=MemoJudge(truth[key])
                    hit=judges[key](dict(candidates=[output]))['top16_hit'] if legal else False
                    row=dict(case=index,frame_key=key,round=repeat,method=method,elapsed_ms=elapsed,
                        cost=float(result.match.cost_per_observation),success=bool(result.success),
                        support=result.match.vertices.correct_count+result.match.centers.correct_count,
                        reported_nfev=result.function_evaluations,candidate=output,legal=legal,geometry_hit=hit)
                    rows.append(row);handle.write(json.dumps(row,allow_nan=False)+'\n');handle.flush()
                if len(rows)%12==0: print(json.dumps(dict(completed=len(rows),total=len(cases)*6)),flush=True)
    paired={(r['case'],r['round'],r['method']):r for r in rows}
    losses=[];ratios=[]
    for index in range(len(cases)):
        for repeat in range(3):
            old=paired[index,repeat,'reference'];new=paired[index,repeat,'analytic']
            ratios.append(old['elapsed_ms']/new['elapsed_ms'])
            if old['geometry_hit'] and not new['geometry_hit']:
                losses.append(dict(case=index,round=repeat,frame_key=old['frame_key']))
    summary=dict(cases=len(cases),measurements=len(rows),rounds=3,local_only=True,
        median_paired_speed_ratio=float(np.median(ratios)),single_candidate_geometry_losses=losses,
        latency_ms={name:dict(zip(('p50','p95','max'),map(float,np.percentile(
            [r['elapsed_ms'] for r in rows if r['method']==name],[50,95,100]))))
            for name in ('reference','analytic')},
        reported_nfev={name:sum(r['reported_nfev'] for r in rows if r['method']==name)
                       for name in ('reference','analytic')},
        adopted=False,full_pipeline_comparison_done=False,
        caveat='Single-candidate kernel results do not establish complete Top16 accuracy or end-to-end speed')
    dump(out/'summary.json',summary)
    status('S2','FIXED_START_COMPARISON_COMPLETE_NOT_ADOPTED',summary=summary,
        pending=['S1 complete call accounting','fixed-work reference for wallclock-sensitive cases',
                 'full-pipeline paired accuracy and timing'])
    print(json.dumps(summary),flush=True)
if __name__=='__main__': main()
