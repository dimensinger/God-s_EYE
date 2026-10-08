"""Local observation-only experiment: rotate middle layer while preserving outer layers."""
import json
import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment,minimize_scalar
from tools.pose_joint_error.reevaluate_four_conditions import RUN,read,coverage_score,layer_angles,bbox
from tools.top64_uniform_error.generator_adapter import scene_from_gt
from tools.top64_uniform_error.recall_v2.iou_layer import render_prediction
from tools.top64_uniform_error.recall_v2.geometry_metric import candidate_geometry_state

def main():
    key='confirmation:0465:J_empirical_v1'
    def get(path):return next(r for r in read(path) if r['frame_key']==key)
    obs=get(RUN/'p2/confirmation/J_empirical_v1/observations.jsonl')
    pred=get(RUN/'p6/solve_B0/predictions.jsonl')
    original=next(c for c in pred['candidates'] if c['rank']==12)
    K=np.asarray(obs['K']);observed=np.asarray(obs['centers_xy']).reshape(-1,2)
    R=cv2.Rodrigues(np.asarray(original['rvec']))[0]
    def adjusted(delta):
        rz=cv2.Rodrigues(np.array([0.,0.,np.radians(delta)]))[0]
        return dict(original,rvec=cv2.Rodrigues(R@rz)[0].ravel().tolist(),
                    theta1_deg=original['theta1_deg']+delta,theta2_deg=original['theta2_deg']-delta)
    def measurement(delta):
        state=candidate_geometry_state(adjusted(delta),K)
        distances=np.linalg.norm(observed[:,None,:]-state['centers_xy'][None,:,:],axis=2)
        rr,cc=linear_sum_assignment(distances**2)
        return float(np.sum(distances[rr,cc]**2)),distances[rr,cc].tolist(),cc.tolist()
    grid=np.linspace(-45,45,361);values=np.array([measurement(d)[0] for d in grid])
    j=int(np.argmin(values));fit=minimize_scalar(lambda d:measurement(d)[0],bounds=(grid[max(0,j-1)],grid[min(len(grid)-1,j+1)]),method='bounded')
    delta=float(fit.x);after=adjusted(delta)
    corner_change=np.max(np.linalg.norm(candidate_geometry_state(after,K)['corners_xy']-candidate_geometry_state(original,K)['corners_xy'],axis=1))
    # GT is accessed only after adjustment was chosen using observations.
    scene=scene_from_gt(get(RUN/'p2/confirmation/J_empirical_v1/hidden_gt.jsonl')['scene'])
    gids=[i for i in scene.gt_render.visible_physical_ids if scene.gt_render.regions_by_physical_id[i].view_angle_deg<80.-1e-10]
    ga=bbox(scene.gt_geometry,scene.rvec_gt,scene.tvec_gt,K)[1]
    evaluations={}
    for label,c in [('before',original),('after',after)]:
        geom,render=render_prediction(scene,c)
        score=coverage_score(scene.gt_render,render,gids)
        evaluations[label]=dict(layer_angles=layer_angles(scene,c),min_coverage=score['min_coverage'],bbox_relative_difference=bbox(geom,c['rvec'],c['tvec'],K)[1]/ga-1)
    result=dict(frame_key=key,rank=12,source=original.get('source'),delta_deg=delta,
                observed_centers=observed.tolist(),before_center_fit=measurement(0),after_center_fit=measurement(delta),
                max_corner_movement_px=float(corner_change),evaluation=evaluations,adjusted_candidate=after,
                method='Grid plus bounded scalar search over [-45,45] degrees; center-only least squares with anonymous one-to-one matching. No GT used in adjustment. Diagnostic only; not deployed.')
    out=RUN/'figures/scene0465_center_adjustment';out.mkdir(exist_ok=True)
    (out/'audit.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(json.dumps(result,indent=2))

if __name__=='__main__':main()
