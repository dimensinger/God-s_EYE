"""Visibility-aware solve and continuous bbox/coverage validation, per-frame or full."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['OMP_NUM_THREADS']='1'
import argparse,json,time
from concurrent.futures import ProcessPoolExecutor,as_completed
import numpy as np
import cv2
from tools.pose_joint_error.reevaluate_four_conditions import RUN,ROOT,read,bbox,coverage_score
from tools.pose_joint_error import run_p3_baseline as bridge
from tools.top64_uniform_error.solver import solve_observation
from tools.top64_uniform_error.generator_adapter import scene_from_gt
from tools.top64_uniform_error.recall_v2.iou_layer import render_prediction
from tools.a192_pose_iou_validation.candidate_visibility import ACTIVE_IMAGE,visibility_masks
from tools.a192_pose_iou_validation.robust_d4_refine import match_state
from tools.a192_pose_iou_validation.d4_adapter import _modules


def initialize():
    cv2.setNumThreads(1);_modules()


def judge(gt,pred):
    scene=scene_from_gt(gt['scene']);_,ga=bbox(scene.gt_geometry,scene.rvec_gt,scene.tvec_gt,scene.K)
    gids=[i for i in scene.gt_render.visible_physical_ids if scene.gt_render.regions_by_physical_id[i].view_angle_deg<80.-1e-10]
    rows=[];first=None
    for c in pred['candidates']:
        geom,render=render_prediction(scene,c,scale=1)
        _,pa=bbox(geom,c['rvec'],c['tvec'],scene.K)
        r=dict(candidate_id=c['candidate_id'],rank=c['rank'],bbox_relative_difference=pa/ga-1,
               bbox_pass=abs(pa/ga-1)<=.05+1e-9,pass_all=False)
        if r['bbox_pass'] and first is None:
            r.update(coverage_score(scene.gt_render,render,gids));r['pass_all']=r['coverage_pass']
            if r['pass_all']:first=c['rank']
        rows.append(r)
    return dict(frame_key=gt['frame_key'],top16_hit=first is not None,first_hit_rank=first,candidates=rows)


def worker(task):
    obs,gt,cfg=task
    bridge.solve_one_roi=lambda record,config,*args:solve_observation(record,config)
    start=time.perf_counter();pred=dict(frame_key=obs['frame_key'],**bridge.solve_frame(obs,cfg,None))
    pred['frame_wall_ms']=1000*(time.perf_counter()-start)
    # Independently rematch saved candidates with their producing ROI, auditing
    # both the saved score and the invisibility exclusion.
    geometry=_modules()[2]; audits=[]
    token=ACTIVE_IMAGE.set(tuple(obs['image_size']))
    try:
        for c in pred['candidates']:
            q=np.r_[c['rvec'],c['tvec'],np.radians([c['theta1_deg'],c['theta2_deg']])]
            vv,cv=visibility_masks(q,np.asarray(obs['K']),geometry)
            roi_audits=[]
            for roi in obs['observed_rois']:
                v=np.asarray([p['xy_full'] for p in roi['points']['vertex']]).reshape(-1,2)
                centers=np.asarray([p['xy_full'] for p in roi['points']['center']]).reshape(-1,2)
                m=match_state(q,v,centers,np.asarray(obs['K']),geometry,3.,3.,saturation_radius_px=3.,correct_radius_px=5.)
                hidden=sum(j is not None and not vis[j] for cm,vis in [(m.vertices,vv),(m.centers,cv)] for j in cm.predicted_indices)
                assert hidden==0
                roi_audits.append(dict(cost=m.cost_per_observation,support=m.vertices.correct_count+m.centers.correct_count))
            assert any(abs(a['cost']-c['point_cost'])<1e-7 and a['support']==c['observation_support'] for a in roi_audits)
            audits.append(dict(rank=c['rank'],hidden_matches=0,visible_vertices=int(sum(vv)),visible_centers=int(sum(cv))))
    finally:ACTIVE_IMAGE.reset(token)
    return dict(prediction=pred,judge=judge(gt,pred),audit=dict(frame_key=obs['frame_key'],candidates=audits))


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--frames',default='0212');ap.add_argument('--workers',type=int,default=6)
    ap.add_argument('--input',default=str(RUN/'p2/confirmation/J_empirical_v1/observations.jsonl'))
    ap.add_argument('--gt',default=str(RUN/'p2/confirmation/J_empirical_v1/hidden_gt.jsonl'))
    ap.add_argument('--config',default=str(RUN/'p6/middle_refined_full512_v1/config.json'))
    ap.add_argument('--output',required=True);args=ap.parse_args()
    from pathlib import Path
    out=Path(args.output);out.mkdir(parents=True,exist_ok=False)
    cfg=json.loads(Path(args.config).read_text())
    cfg.update(self_visibility=True,record_before_middle=False)
    (out/'config.json').write_text(json.dumps(cfg,indent=2),encoding='utf-8')
    obs=read(Path(args.input));gt={r['frame_key']:r for r in read(Path(args.gt))}
    if args.frames!='all':obs=[r for r in obs if r['frame_key'].split(':')[1] in args.frames.split(',')]
    start=time.perf_counter();rows=[]
    def status(state):
        s=dict(state=state,completed=len(rows),total=len(obs),hits=sum(r['judge']['top16_hit'] for r in rows),elapsed_s=time.perf_counter()-start)
        (out/'status.json').write_text(json.dumps(s),encoding='utf-8');return s
    status('RUNNING')
    files={k:(out/n).open('w',encoding='utf-8') for k,n in [('prediction','predictions.jsonl'),('judge','judge_rows.jsonl'),('audit','visibility_audit.jsonl')]}
    try:
        with ProcessPoolExecutor(max_workers=args.workers,initializer=initialize) as pool:
            futures=[pool.submit(worker,(r,gt[r['frame_key']],cfg)) for r in obs]
            for future in as_completed(futures):
                row=future.result();rows.append(row)
                for k,f in files.items():f.write(json.dumps(row[k])+'\n');f.flush()
                print(json.dumps(status('RUNNING')),flush=True)
        summary=dict(**status('COMPLETE'),failures=[r['judge']['frame_key'] for r in rows if not r['judge']['top16_hit']],
                     top1_hits=sum(r['judge']['first_hit_rank']==1 for r in rows),input_path=args.input)
        (out/'summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8');print(json.dumps(summary),flush=True)
    except BaseException:status('FAILED');raise
    finally:
        for f in files.values():f.close()


if __name__=='__main__':main()
