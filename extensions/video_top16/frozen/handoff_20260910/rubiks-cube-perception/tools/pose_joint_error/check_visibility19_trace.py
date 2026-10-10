"""Evaluate a small GT-selected diagnostic sample of recorded intermediate poses."""
import json
import numpy as np
from scipy.optimize import linear_sum_assignment
from tools.pose_joint_error.reevaluate_four_conditions import RUN,read,bbox,coverage_score
from tools.top64_uniform_error.generator_adapter import scene_from_gt
from tools.top64_uniform_error.recall_v2.iou_layer import render_prediction
from tools.a192_pose_iou_validation.robust_d4_refine import project_state
from tools.a192_pose_iou_validation.d4_adapter import _modules

def main():
    root=RUN/'p6/visibility19_analysis_v1';geometry=_modules()[2]
    gt={r['frame_key'].split(':')[1]:r['scene'] for r in read(RUN/'p2/confirmation/J_observed_replacements_v1/hidden_gt.jsonl')}
    output=[]
    for number in ['0115','0171']:
        directory=root/('trace_'+number);g=gt[number];scene=scene_from_gt(g)
        initial=read(directory/'S2S3_initial_candidates.jsonl')
        final=read(directory/'S6_final_selection.jsonl')
        pool={r['candidate_id']:dict(r,axis='z') for r in initial+final if 'candidate_id' in r}
        for r in read(directory/'S5_refine.jsonl'):
            c=r.get('child')
            if c:pool[c['candidate_id']]=dict(c,axis='z')
        finalids={r['candidate_id'] for r in final if r.get('decision')=='SELECTED'}
        poolids={r['candidate_id'] for r in final if 'candidate_id' in r}
        for c in pool.values():
            errors=[]
            for a,b in zip(project_state(np.asarray(c['q']),np.asarray(g['K']),geometry),(g['corners_xy'],g['centers_xy'])):
                d=np.linalg.norm(a[:,None]-np.asarray(b)[None,:],axis=2);rr,cc=linear_sum_assignment(d);errors.extend(d[rr,cc])
            c['gt_projection_rms']=float(np.sqrt(np.mean(np.square(errors))))
        sample=sorted(pool.values(),key=lambda c:c['gt_projection_rms'])[:10]
        _,ga=bbox(scene.gt_geometry,scene.rvec_gt,scene.tvec_gt,scene.K)
        ids=[i for i in scene.gt_render.visible_physical_ids if scene.gt_render.regions_by_physical_id[i].view_angle_deg<80.-1e-10]
        results=[]
        for c in sample:
            geom,render=render_prediction(scene,c,scale=1)
            _,pa=bbox(geom,c['rvec'],c['tvec'],scene.K)
            cov=coverage_score(scene.gt_render,render,ids)
            results.append(dict(candidate_id=c['candidate_id'],support=c['support_total'],cost=c['point_cost'],gt_projection_rms=c['gt_projection_rms'],in_retained_pool=c['candidate_id'] in poolids,selected=c['candidate_id'] in finalids,bbox_difference=pa/ga-1,min_coverage=cov['min_coverage'],passed=abs(pa/ga-1)<=.05+1e-9 and cov['coverage_pass']))
        result=dict(frame=number,total_recorded=len(pool),initial_best_support=max(r['support_total'] for r in initial),diagnostic_selection='ten smallest GT anonymous all-model-point RMS distances; evaluation only',sample=results)
        output.append(result);print(json.dumps(result),flush=True)
    (root/'trace_sample_evaluation.json').write_text(json.dumps(output,indent=2),encoding='utf-8')

if __name__=='__main__':main()
