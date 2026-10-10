"""Paired worker with shared exact offline renders; frozen inference stays unchanged."""
import time
import numpy as np
from .experimental_inference import solve_frame
from .candidate_helpers import state
from .geometry_adapter import geometry
from .judge_cache import MemoJudge
from tools.pose_joint_error import run_p3_baseline as bridge
from tools.top64_uniform_error.solver import solve_observation,_legal
from tools.a192_pose_iou_validation.candidate_visibility import ACTIVE_IMAGE,visibility_masks
from tools.a192_pose_iou_validation.robust_d4_refine import match_state

def audit(prediction,sub):
    g=geometry();K=np.asarray(sub['K'],float);candidates=prediction['candidates']
    assert len(candidates)<=16
    token=ACTIVE_IMAGE.set(tuple(sub['image_size']))
    try:
        for rank,c in enumerate(candidates,1):
            q=state(c);assert c['rank']==rank and np.isfinite(q).all() and _legal(dict(q=q),g)
            m=match_state(q,sub['vertices_xy'],sub['centers_xy'],K,g,3.,3.,saturation_radius_px=3.,correct_radius_px=5.)
            assert abs(m.cost_per_observation-c['point_cost'])<1e-7
            assert m.vertices.correct_count+m.centers.correct_count==c['observation_support']
            vv,cc=visibility_masks(q,K,g)
            assert all(j is None or vis[j] for cm,vis in ((m.vertices,vv),(m.centers,cc)) for j in cm.predicted_indices)
    finally: ACTIVE_IMAGE.reset(token)
    return dict(passed=True,candidates=len(candidates))

def worker(task):
    obs,truth,cfg=task;assert len(obs['observed_rois'])==1;start=time.perf_counter()
    sub=bridge.sub_observation(obs,obs['observed_rois'][0])
    if not len(sub['vertices_xy'])+len(sub['centers_xy']):
        pred=dict(frame_key=obs['frame_key'],candidates=[],status='UNOBSERVED',empty_slots=16)
        verdict=dict(frame_key=obs['frame_key'],top16_hit=False,first_hit_rank=None,candidates=[])
        return dict(frame_key=obs['frame_key'],prediction=pred,judge=verdict,baseline_prediction=pred,
            baseline_judge=verdict,output_audit=dict(passed=True,candidates=0),elapsed_s=time.perf_counter()-start)
    previous=bridge.solve_one_roi
    bridge.solve_one_roi=lambda record,config,*a:solve_observation(record,config)
    try: baseline=dict(frame_key=obs['frame_key'],**bridge.solve_frame(obs,cfg,None))
    finally: bridge.solve_one_roi=previous
    # The callback passes only the already computed observed-point B0 prediction.
    predicted=solve_frame(obs,cfg,baseline_call=lambda *a:baseline)
    predicted['frame_key']=obs['frame_key']
    baseline_audit=audit(baseline,sub);new_audit=audit(predicted,sub)
    # Ground truth is first used here, after both predictions are complete.
    judge=MemoJudge(truth);baseline_judge=judge(baseline);new_judge=judge(predicted)
    return dict(frame_key=obs['frame_key'],baseline_prediction=baseline,baseline_judge=baseline_judge,
        prediction=predicted,judge=new_judge,output_audit=new_audit,baseline_audit=baseline_audit,
        elapsed_s=time.perf_counter()-start,evaluation_impl='shared_existing_MemoJudge',
        evaluation_renders=judge.renders,
        note='Only identical offline render work is reused; not a pose speed benchmark')
