"""Once-only paired confirmation of the frozen observed-point inference pipeline."""
import os
for name in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'): os.environ[name]='1'
import argparse,hashlib,json,platform,sys,time,traceback
from pathlib import Path
from concurrent.futures import as_completed
from .safe_execution import CheckpointPool,progress_snapshot
import numpy as np
from .common import RUN,load,dump,csv_rows,status

def verify_sources(frozen):
    for source,digest in frozen['source_versions'].items():
        if hashlib.sha256(Path(source).read_bytes()).hexdigest()!=digest:
            raise RuntimeError('Frozen source changed: '+source)

def initialize():
    import cv2
    from tools.pose_joint_error.run_visibility_validation import initialize as prepare
    cv2.setNumThreads(1);prepare()

def worker(task):
    obs,gt,cfg=task
    from tools.pose_joint_error.run_visibility_validation import worker as old_worker
    from tools.pose_joint_error.run_p3_baseline import sub_observation
    from .experimental_inference import solve_frame
    from .judge_cache import MemoJudge
    from .candidate_helpers import state
    from .geometry_adapter import geometry
    from tools.a192_pose_iou_validation.candidate_visibility import ACTIVE_IMAGE,visibility_masks
    from tools.a192_pose_iou_validation.robust_d4_refine import match_state
    from tools.top64_uniform_error.solver import _legal
    started=time.perf_counter();assert len(obs['observed_rois'])==1
    sub=sub_observation(obs,obs['observed_rois'][0]);n=len(sub['vertices_xy'])+len(sub['centers_xy'])
    if not n:
        prediction=dict(frame_key=obs['frame_key'],candidates=[],status='UNOBSERVED',empty_slots=16)
        verdict=dict(frame_key=obs['frame_key'],top16_hit=False,first_hit_rank=None,candidates=[])
        return dict(frame_key=obs['frame_key'],prediction=prediction,judge=verdict,
            baseline_prediction=prediction,baseline_judge=verdict,output_audit=dict(passed=True,candidates=0),
            elapsed_s=time.perf_counter()-started,empty_input_retained=True)
    baseline=old_worker((obs,gt,cfg))
    predicted=solve_frame(obs,cfg,baseline_call=lambda *a:baseline['prediction'])
    predicted['frame_key']=obs['frame_key'];candidates=predicted['candidates'];assert len(candidates)<=16
    K=np.asarray(sub['K'],float);g=geometry();token=ACTIVE_IMAGE.set(tuple(sub['image_size']))
    try:
        for rank,candidate in enumerate(candidates,1):
            q=state(candidate);assert candidate['rank']==rank and np.isfinite(q).all() and _legal(dict(q=q),g)
            match=match_state(q,sub['vertices_xy'],sub['centers_xy'],K,g,3.,3.,saturation_radius_px=3.,correct_radius_px=5.)
            assert abs(match.cost_per_observation-candidate['point_cost'])<1e-7
            assert match.vertices.correct_count+match.centers.correct_count==candidate['observation_support']
            vv,cc=visibility_masks(q,K,g)
            assert all(j is None or vis[j] for cm,vis in ((match.vertices,vv),(match.centers,cc)) for j in cm.predicted_indices)
    finally: ACTIVE_IMAGE.reset(token)
    identical=[c['candidate_id'] for c in candidates]==[c['candidate_id'] for c in baseline['prediction']['candidates']]
    verdict=baseline['judge'] if identical else MemoJudge(gt)(predicted)
    return dict(frame_key=obs['frame_key'],baseline_prediction=baseline['prediction'],baseline_judge=baseline['judge'],
        prediction=predicted,judge=verdict,output_audit=dict(passed=True,candidates=len(candidates)),
        baseline_reused_exactly=identical,elapsed_s=time.perf_counter()-started,
        note='Paired cached-B0 experiment; inference timing excludes the shared B0 and is not end-to-end latency')

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--workers',type=int,default=6);args=parser.parse_args()
    frozen=json.loads((RUN/'p5/frozen_balanced_solver.json').read_text());verify_sources(frozen)
    data=RUN/'p5/confirmation512_v1';out=RUN/'p5/paired_confirmation512_v1'
    assert json.loads((data/'input_audit/summary.json').read_text())['passed']
    obs=load(data/'observations.jsonl');truth={r['frame_key']:r for r in load(data/'hidden_gt.jsonl')}
    assert len(obs)==len(truth)==512
    out.mkdir(parents=True,exist_ok=True);path=out/'results.jsonl';rows=load(path) if path.exists() else []
    done={r['frame_key'] for r in rows};assert len(done)==len(rows) and done.issubset(truth)
    import cv2,scipy
    config=dict(variant=frozen['variant'],input=str(data),workers=args.workers,
        legacy_config=frozen['legacy_config'],inference_entry=frozen['runtime_entry'],
        python=sys.version,executable=sys.executable,numpy=np.__version__,opencv=cv2.__version__,
        scipy=scipy.__version__,platform=platform.platform(),shared_exact_baseline=True,
        frozen_source_versions=frozen['source_versions'],output_schema='paired_confirmation_v1')
    if (out/'config.json').exists():
        previous=json.loads((out/'config.json').read_text())
        assert previous['frozen_source_versions']==config['frozen_source_versions'] and previous['input']==config['input']
    else: dump(out/'config.json',config)
    start=time.perf_counter()
    def progress(state):
        summary=dict(state=state,completed=len(rows),total=512,
            baseline_hits=sum(r['baseline_judge']['top16_hit'] for r in rows),
            hits=sum(r['judge']['top16_hit'] for r in rows),errors=sum('exception' in r for r in rows),
            elapsed_this_invocation_s=time.perf_counter()-start)
        progress_snapshot(out/'status.json',summary)
        if len(rows)%16==0 or state!='RUNNING': print(json.dumps(summary),flush=True)
        return summary
    status('p5','INDEPENDENT_CONFIRMATION_RUNNING',completed=len(rows),total=512,input=str(data),default_replaced=False)
    progress('RUNNING')
    tasks=[(o,truth[o['frame_key']],frozen['legacy_config']) for o in obs if o['frame_key'] not in done]
    try:
        with path.open('a',encoding='utf-8') as handle:
            with CheckpointPool(max_workers=args.workers,initializer=initialize) as pool:
                from .confirmation_shared_eval import worker as evaluation_worker
                futures={pool.submit(evaluation_worker,t):t[0]['frame_key'] for t in tasks}
                for future in as_completed(futures):
                    key=futures[future]
                    try: row=future.result()
                    except Exception:
                        verdict=dict(frame_key=key,top16_hit=False,first_hit_rank=None,candidates=[])
                        row=dict(frame_key=key,exception=traceback.format_exc(),prediction=dict(candidates=[]),
                            baseline_prediction=dict(candidates=[]),judge=verdict,baseline_judge=verdict,
                            output_audit=dict(passed=False),unresolved_failure=True)
                    rows.append(row);handle.write(json.dumps(row,allow_nan=False)+'\n');handle.flush();progress('RUNNING')
    except BaseException:
        progress('INTERRUPTED');raise
    verify_sources(frozen)
    summary=progress('COMPLETE' if len(rows)==512 else 'INCOMPLETE')
    summary.update(frames=len(rows),top1=sum(r['judge']['first_hit_rank']==1 for r in rows),
        baseline_top1=sum(r['baseline_judge']['first_hit_rank']==1 for r in rows),
        gains=sorted(r['frame_key'] for r in rows if r['judge']['top16_hit'] and not r['baseline_judge']['top16_hit']),
        losses=sorted(r['frame_key'] for r in rows if not r['judge']['top16_hit'] and r['baseline_judge']['top16_hit']),
        default_replaced=False,sources_unchanged_after_execution=True,independent_confirmation_done=True)
    summary['accuracy_pass']=len(rows)==512 and summary['hits']>=385 and summary['hits']>summary['baseline_hits'] and summary['top1']>=summary['baseline_top1'] and not summary['errors']
    summary['conservative_release_pass']=summary['accuracy_pass'] and not summary['losses']
    summary['full_output_audit_pending']=True
    dump(out/'summary.json',summary)
    csv_rows(out/'paired_comparison.csv',[dict(frame_key=r['frame_key'],baseline_hit=r['baseline_judge']['top16_hit'],
        hit=r['judge']['top16_hit'],baseline_rank=r['baseline_judge']['first_hit_rank'],rank=r['judge']['first_hit_rank'])
        for r in sorted(rows,key=lambda r:r['frame_key'])])
    status('p5','CONFIRMATION_FINISHED_OUTPUT_AUDIT_PENDING',summary=summary,
        next='Verify all saved candidates and finalize acceptance; never tune on this set')
    print(json.dumps(summary),flush=True)
if __name__=='__main__': main()
