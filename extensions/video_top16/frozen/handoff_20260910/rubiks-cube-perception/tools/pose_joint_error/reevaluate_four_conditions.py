"""512-frame Top16 evaluation: corresponding layer, 10deg, 5% bbox, 50% GT coverage.

White geometry is modulo proper cube rotations and 90-degree face turns.
The closest proper cube rotation of the two base poses fixes correspondence
BEFORE consulting the layer labels or turn angles. No reflection is allowed.
"""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['OMP_NUM_THREADS']='1'
import argparse
import itertools
import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from types import SimpleNamespace
import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment
from core.metrics.facelet_geometry import build_facelet_geometry, render_facelet_regions, polygon_regions_iou
from tools.top64_uniform_error.generator_adapter import scene_from_gt

ROOT=Path(__file__).resolve().parents[2]
RUN=ROOT/'artifacts/pose_joint_error_v1/20260922_run001'
EPS=1e-9

def cube_rotations():
    result=[]
    for perm in itertools.permutations(range(3)):
        for signs in itertools.product((-1,1),repeat=3):
            matrix=np.eye(3)[:,perm]*np.array(signs)
            if np.linalg.det(matrix)>.5:result.append(matrix)
    return np.array(result)

ROTATIONS=cube_rotations()

def read(path):
    with path.open(encoding='utf-8') as f:return [json.loads(line) for line in f if line.strip()]

def angle_delta(pred,gt):
    return np.abs((np.asarray(pred)-np.asarray(gt)+45.)%90.-45.)

def layer_angles(scene,candidate):
    rg=cv2.Rodrigues(np.asarray(scene.rvec_gt,dtype=float).reshape(3))[0]
    rp=cv2.Rodrigues(np.asarray(candidate['rvec'],dtype=float).reshape(3))[0]
    relative=rg.T@rp
    traces=np.einsum('kij,ij->k',ROTATIONS,relative)
    index=int(np.argmax(traces));sym=ROTATIONS[index]
    pose_delta=float(np.degrees(np.arccos(np.clip((traces[index]-1)/2,-1,1))))
    pa=candidate.get('axis');ga=scene.axis
    pt=np.array([candidate.get('theta1_deg') or 0.,candidate.get('theta2_deg') or 0.])
    gt=np.array([scene.theta1_deg,scene.theta2_deg])
    # Per-face outward-clockwise convention: reversing the axis exchanges sides,
    # but does not negate the stored per-face angles.
    mapped_axis=None;swapped=False
    if pa is not None:
        mapped=sym[:,{'x':0,'y':1,'z':2}[pa]]
        j=int(np.argmax(abs(mapped)));mapped_axis='xyz'[j]
        swapped=bool(mapped[j]<0)
        if swapped:pt=pt[::-1]
    if ga is None:
        layer_ok=True
        errors=angle_delta(pt,[0.,0.])
    elif pa is None:
        layer_ok=False;errors=angle_delta([0.,0.],gt)
    else:
        layer_ok=mapped_axis==ga
        errors=angle_delta(pt,gt)
    return dict(layer_pass=bool(layer_ok),angle_pass=bool(np.max(errors)<=10.+EPS),
        angle_errors_deg=errors.tolist(),max_angle_error_deg=float(np.max(errors)),
        aligned_pred_angles_deg=pt.tolist(),gt_angles_deg=gt.tolist(),
        gt_axis=ga,pred_axis=pa,mapped_pred_axis=mapped_axis,sides_swapped=swapped,
        base_rotation_difference_deg=pose_delta,symmetry_index=index,
        symmetry_tied=bool(np.sum(np.abs(traces-traces[index])<1e-10)>1))

def bbox(geometry,rvec,tvec,K):
    rot=cv2.Rodrigues(np.asarray(rvec,dtype=float).reshape(3))[0]
    xyz=geometry.corners_model.reshape(-1,3)@rot.T+np.asarray(tvec).reshape(3)
    if not np.isfinite(xyz).all() or np.any(xyz[:,2]<=0):raise ValueError('INVALID_DEPTH')
    h=xyz@K.T;xy=h[:,:2]/h[:,2:]
    lo=xy.min(0);hi=xy.max(0)
    return np.r_[lo,hi].tolist(),float(np.prod(hi-lo))

def match_coverage(matrix,gids,pids):
    n,m=matrix.shape
    if not n:return dict(coverage_pass=False,min_coverage=None,pairs=[],reason='NO_EVALUABLE_GT')
    utility=np.zeros((n,m+n))
    utility[:,:m]=(matrix>=.5-EPS)*(n+1)+matrix
    rr,cc=linear_sum_assignment(-utility)
    pairs=[dict(gt_id=int(gids[r]),pred_id=int(pids[c]) if c<m else None,
        coverage=float(matrix[r,c]) if c<m else 0.) for r,c in zip(rr,cc)]
    return dict(coverage_pass=all(p['coverage']>=.5-EPS for p in pairs),
        min_coverage=min(p['coverage'] for p in pairs),pairs=pairs,reason='OK')

def coverage_score(gt_render,pred_render,gids):
    pids=list(pred_render.visible_physical_ids)
    matrix=np.zeros((len(gids),len(pids)))
    def bounds(region):
        xy=np.vstack(region.polygons_xy)
        return xy.min(0),xy.max(0)
    pb={pid:bounds(pred_render.regions_by_physical_id[pid]) for pid in pids}
    for i,gid in enumerate(gids):
        gr=gt_render.regions_by_physical_id[gid];lo,hi=bounds(gr)
        for j,pid in enumerate(pids):
            pl,ph=pb[pid]
            if np.any(hi<=pl) or np.any(ph<=lo):continue
            value=polygon_regions_iou(gr,pred_render.regions_by_physical_id[pid])
            if value.iou is None:raise ValueError('INDETERMINATE_POLYGON_INTERSECTION')
            matrix[i,j]=value.intersection_area_px2/gr.area_px2
    score=match_coverage(matrix,gids,pids)
    for pair in score['pairs']:
        region=gt_render.regions_by_physical_id[pair['gt_id']]
        pair.update(gt_area=region.area_px2,intersection_area=pair['coverage']*region.area_px2,gt_angle_deg=region.view_angle_deg)
    return score

def evaluate(task):
    gt,pred,old=task
    cv2.setNumThreads(1)
    scene=scene_from_gt(gt['scene'])
    if scene.gt_render.status.value!='OK':raise ValueError('INVALID_GT_RENDER')
    gb,ga=bbox(scene.gt_geometry,scene.rvec_gt,scene.tvec_gt,scene.K)
    gids=[i for i in scene.gt_render.visible_physical_ids if scene.gt_render.regions_by_physical_id[i].view_angle_deg<80.-1e-10]
    candidates=sorted(pred['candidates'],key=lambda c:c['rank'])[:16]
    rows=[];first_hit=None
    for c in candidates:
        record=dict(candidate_id=c['candidate_id'],rank=c['rank'],**layer_angles(scene,c))
        axis=c.get('axis')
        geom=build_facelet_geometry(scene.physical_to_slot,active_axis=axis,
            positive_layer_angle_deg=c.get('theta1_deg') or 0.,negative_layer_angle_deg=c.get('theta2_deg') or 0.)
        try:pb,pa=bbox(geom,c['rvec'],c['tvec'],scene.K)
        except ValueError:
            record.update(valid=False,bbox_pass=False,coverage_pass=None,pass_all=False)
            rows.append(record);continue
        record.update(valid=True,pred_bbox=pb,pred_bbox_area=pa,bbox_relative_difference=pa/ga-1,
            bbox_pass=bool(abs(pa/ga-1)<=.05+EPS),coverage_pass=None,pass_all=False)
        cheap=record['layer_pass'] and record['angle_pass'] and record['bbox_pass']
        if cheap and first_hit is None:
            rendered=render_facelet_regions(geom,camera_matrix=scene.K,
                rotation_model_to_camera=cv2.Rodrigues(np.asarray(c['rvec'],dtype=float))[0],
                translation_model_to_camera=np.asarray(c['tvec'],dtype=float),image_size=(scene.width,scene.height))
            if rendered.status.value!='OK':raise ValueError('INVALID_PRED_RENDER')
            record.update(coverage_score(scene.gt_render,rendered,gids))
            record['pass_all']=bool(record['coverage_pass'])
            if record['pass_all']:first_hit=c['rank']
        else:record['coverage_not_evaluated_reason']='EARLIER_CANDIDATE_PASSED' if cheap else 'FAILED_OTHER_CONDITION'
        rows.append(record)
    return dict(frame_key=gt['frame_key'],candidate_count=len(candidates),gt_bbox=gb,gt_bbox_area=ga,
        gt_axis=scene.axis,gt_angles=[scene.theta1_deg,scene.theta2_deg],eval_ids=gids,
        old_iou_top16_hit=old['continuous_top16_hit'],top16_hit=first_hit is not None,first_hit_rank=first_hit,candidates=rows)

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--workers',type=int,default=6)
    ap.add_argument('--output',type=Path,default=RUN/'p6/judge_four_conditions_v1')
    args=ap.parse_args();args.output.mkdir(parents=True,exist_ok=False)
    gt=read(RUN/'p2/confirmation/J_empirical_v1/hidden_gt.jsonl')
    pred={r['frame_key']:r for r in read(RUN/'p6/solve_B0/predictions.jsonl')}
    old={r['frame_key']:r for r in read(RUN/'p6/judge_continuous_iou_all16_v2/rows.jsonl')}
    assert len(gt)==len(pred)==len(old)==512
    contract=dict(layer_rule='Choose nearest of 24 proper cube base-orientation correspondences, independently of layer angles; mapped candidate axis must equal GT axis. Side reversal swaps outward-clockwise angles without negation. Check BOTH outer-layer angles, including static zero side.',
        static_rule='GT axis=None has no distinguished turning axis; candidate both outer-layer deviations from zero must be <=10 degrees.',
        angle_rule='Per corresponding outer layer: circular distance modulo 90 degrees <=10. This evaluates instantaneous anonymous white geometry, not historical motion direction or color state.',
        bbox_rule='abs(pred_area/GT_area - 1)<=0.05; full floating projected 54-facelet-corner envelope; no rounding, no padding, no image clipping',
        coverage_rule='One-to-one anonymous GT/pred visible facelet matching, maximizing number of coverage>=0.5 pairs before total coverage. All GT visible, angle<80 degree facelets must have intersection/GT_area>=0.5. Same continuous facelet-shell polygons as prior reevaluation.',
        candidate_rule='Any single saved Top16 candidate must satisfy all four conditions; no mixing conditions from different candidates. Stop expensive coverage work once a hit proves membership; failure means all candidates exhausted.',
        numerical_boundary_slack=EPS,thresholds=dict(angle_deg=10,bbox_relative=.05,gt_coverage=.5,grazing_deg=80))
    (args.output/'contract.json').write_text(json.dumps(contract,indent=2),encoding='utf-8')
    start=time.perf_counter();rows=[]
    def status(state):
        (args.output/'status.json').write_text(json.dumps(dict(state=state,completed=len(rows),expected=512,hits=sum(r['top16_hit'] for r in rows))),encoding='utf-8')
    status('RUNNING')
    try:
        with ProcessPoolExecutor(max_workers=args.workers) as pool,(args.output/'rows.jsonl').open('x',encoding='utf-8') as f:
            for row in pool.map(evaluate,[(r,pred[r['frame_key']],old[r['frame_key']]) for r in gt],chunksize=1):
                rows.append(row);f.write(json.dumps(row)+'\n');f.flush()
                if len(rows)%16==0:
                    status('RUNNING');print(json.dumps(dict(done=len(rows),hits=sum(r['top16_hit'] for r in rows),elapsed=round(time.perf_counter()-start,1))),flush=True)
        stages={}
        for label,conditions in [('layer',['layer_pass']),('layer_and_angle',['layer_pass','angle_pass']),('layer_angle_bbox',['layer_pass','angle_pass','bbox_pass'])]:
            stages[label]=sum(any(c.get('valid') and all(c[k] for k in conditions) for c in r['candidates']) for r in rows)
        failures=[r for r in rows if not r['top16_hit']]
        summary=dict(total=512,hits=sum(r['top16_hit'] for r in rows),rate=sum(r['top16_hit'] for r in rows)/512,
            old_iou_hits=sum(r['old_iou_top16_hit'] for r in rows),stages=stages,
            failures=[r['frame_key'] for r in failures],no_candidates=[r['frame_key'] for r in rows if not r['candidate_count']],
            newly_passing=[r['frame_key'] for r in rows if r['top16_hit'] and not r['old_iou_top16_hit']],
            newly_failing=[r['frame_key'] for r in rows if not r['top16_hit'] and r['old_iou_top16_hit']],
            top1_hits=sum(r['first_hit_rank']==1 for r in rows),
            coverage_calls=sum(c.get('coverage_pass') is not None for r in rows for c in r['candidates']),elapsed_s=time.perf_counter()-start)
        (args.output/'summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8');status('COMPLETE')
        print(json.dumps(summary),flush=True)
    except BaseException:status('FAILED');raise

if __name__=='__main__':main()
