"""Fixed 64-frame pilot: replace only legacy-entry-blocked ROI proposals."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['OMP_NUM_THREADS']='1'
import json,argparse,time,hashlib
from concurrent.futures import ProcessPoolExecutor,as_completed
import numpy as np
from .common import ROOT,RUN,load,dump,csv_rows,status
from .mixed_initializers import generate_mixed,DEFAULT

def worker(task):
    obs,gt,baseline,cfg=task
    from tools.pose_joint_error.run_p3_baseline import sub_observation
    from tools.pose_joint_error.run_visibility_validation import judge
    from tools.a192_pose_iou_validation.candidate_visibility import ACTIVE_IMAGE
    from tools.a192_pose_iou_validation.robust_d4_refine import match_state
    from tools.pose_mixed_joint.geometry_adapter import geometry
    assert len(obs['observed_rois'])==1
    sub=sub_observation(obs,obs['observed_rois'][0])
    blocked=len(sub['vertices_xy'])<4 or len(sub['centers_xy'])<1
    if not blocked:
        return dict(frame_key=obs['frame_key'],route='unchanged_cached_B0',
                    prediction=baseline['prediction'],judge=baseline['judge'])
    result=generate_mixed(sub,cfg)
    if not result['candidates']:
        return dict(frame_key=obs['frame_key'],route='no_new_proposal_keep_B0',
                    prediction=baseline['prediction'],judge=baseline['judge'],new_generation=result)
    pred=dict(frame_key=obs['frame_key'],**result)
    token=ACTIVE_IMAGE.set(tuple(sub['image_size']))
    try:
        for c in pred['candidates']:
            q=np.r_[c['rvec'],c['tvec'],np.radians([c['theta1_deg'],c['theta2_deg']])]
            m=match_state(q,sub['vertices_xy'],sub['centers_xy'],np.asarray(sub['K']),geometry(),
                          3.,3.,saturation_radius_px=3.,correct_radius_px=5.)
            assert abs(m.cost_per_observation-c['point_cost'])<1e-8
            assert m.vertices.correct_count+m.centers.correct_count==c['observation_support']
    finally: ACTIVE_IMAGE.reset(token)
    return dict(frame_key=obs['frame_key'],route='mixed_entry_replacement',prediction=pred,
                judge=judge(gt,pred),new_generation_ms=result['timings']['total_ms'])

def main():
    p=argparse.ArgumentParser();p.add_argument('--workers',type=int,default=2);args=p.parse_args()
    assert json.loads((RUN/'p1/status.json').read_text())['state']=='PASS_DIAGNOSTICS'
    assert json.loads((RUN/'independent_geometry_tests/run003/summary.json').read_text())['passed']
    out=RUN/'p3/pilot64_v1';out.mkdir(parents=True,exist_ok=False)
    cfg={**DEFAULT,'kinds':['C3','C2V','C1V']}
    dump(out/'config.json',dict(generator=cfg,route='legacy_entry_blocked_only',
        sample='p1/A11',baseline='p1/baseline',unchanged_entries_use_saved_B0=True,
        no_center_D4_branch='NOT_IMPLEMENTED',score_and_uncertainty_ablations='NOT_STARTED'))
    names=['mixed_initializers.py','mixed_refine.py','geometry_adapter.py']
    dump(out/'source_versions.json',{n:hashlib.sha256((ROOT/'tools/pose_mixed_joint'/n).read_bytes()).hexdigest() for n in names})
    obs=load(RUN/'p1/A11/observations.jsonl');gt={r['frame_key']:r for r in load(RUN/'p1/A11/hidden_gt.jsonl')}
    baseline={r['frame_key']:r for r in load(RUN/'p1/baseline/results.jsonl') if r['condition']=='A11'}
    rows=[];start=time.perf_counter()
    status('p3','PILOT_RUNNING',total=64,completed=0,default_solver_unchanged=True)
    with (out/'results.jsonl').open('w',encoding='utf-8') as handle:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            futures={pool.submit(worker,(o,gt[o['frame_key']],baseline[o['frame_key']],cfg)):o['frame_key'] for o in obs}
            for future in as_completed(futures):
                try: row=future.result()
                except Exception:
                    import traceback
                    key=futures[future]
                    row=dict(frame_key=key,route='EXCEPTION',exception=traceback.format_exc(),
                        prediction=dict(candidates=[]),judge=dict(top16_hit=False,first_hit_rank=None))
                rows.append(row);handle.write(json.dumps(row,allow_nan=False)+'\n');handle.flush()
                dump(out/'status.json',dict(state='RUNNING',completed=len(rows),total=64,
                    hits=sum(r['judge']['top16_hit'] for r in rows)))
    bykey={r['frame_key']:r for r in rows}
    gains=[k for k,r in bykey.items() if r['judge']['top16_hit'] and not baseline[k]['judge']['top16_hit']]
    losses=[k for k,r in bykey.items() if not r['judge']['top16_hit'] and baseline[k]['judge']['top16_hit']]
    summary=dict(frames=len(rows),baseline_hits=sum(r['judge']['top16_hit'] for r in baseline.values()),
        new_hits=sum(r['judge']['top16_hit'] for r in rows),gains=sorted(gains),losses=sorted(losses),
        baseline_top1=sum(r['judge']['first_hit_rank']==1 for r in baseline.values()),
        new_top1=sum(r['judge']['first_hit_rank']==1 for r in rows),
        new_branch_frames=sum(r['route']=='mixed_entry_replacement' for r in rows),
        errors=sum('exception' in r for r in rows),elapsed_s=time.perf_counter()-start,
        caveat='Stratified development pilot, not full500 or independent confirmation; cached unchanged branch prevents rerun noise.')
    dump(out/'summary.json',summary);dump(out/'status.json',dict(state='COMPLETE',**summary))
    csv_rows(out/'paired_comparison.csv',[dict(frame_key=k,route=r['route'],baseline_hit=baseline[k]['judge']['top16_hit'],
        new_hit=r['judge']['top16_hit'],first_rank=r['judge']['first_hit_rank']) for k,r in sorted(bykey.items())])
    status('p3','PILOT_COMPLETE_NOT_ACCEPTED',summary=summary,next='review pilot gains/losses and remaining branch coverage')
if __name__=='__main__': main()
