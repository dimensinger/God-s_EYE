"""Audit saved matches against candidate self-visibility; do not change solver."""
import json
import numpy as np
from tools.pose_joint_error.reevaluate_four_conditions import RUN, read
from tools.top64_uniform_error.generator_adapter import scene_from_gt
from tools.a192_pose_iou_validation.sequence_generator import frame_from_state
from tools.a192_pose_iou_validation.d4_adapter import _modules
from tools.a192_pose_iou_validation.robust_d4_refine import project_state
from tools.a192_pose_iou_validation.robust_d4_matching import match_anonymous


def main():
    key='confirmation:0212:J_empirical_v1'
    def get(path):return next(r for r in read(path) if r['frame_key']==key)
    obs=get(RUN/'p2/confirmation/J_empirical_v1/observations.jsonl')
    gt=get(RUN/'p2/confirmation/J_empirical_v1/hidden_gt.jsonl')
    pred=get(RUN/'p6/middle_refined_full512_v1/predictions.jsonl')
    base=scene_from_gt(gt['scene']); geometry=_modules()[2]
    result=[]
    for c in pred['candidates']:
        q=np.r_[c['rvec'],c['tvec'],np.radians([c['theta1_deg'],c['theta2_deg']])]
        pv,pc=project_state(q,base.K,geometry)
        scene=frame_from_state(base,212,c['rvec'],c['tvec'],c['axis'],c['theta1_deg'],c['theta2_deg'])
        # Match projected geometry by coordinates because point-order conventions
        # may differ between the standalone solver and generator.
        maps=[]
        for xy,ref,vis in [(pv,scene.corners_xy,scene.gt_visible_corner_mask),(pc,scene.centers_xy,scene.gt_visible_center_mask)]:
            distances=np.linalg.norm(xy[:,None]-ref[None,:],axis=2)
            ids=np.argmin(distances,axis=1)
            assert distances[np.arange(len(xy)),ids].max()<1e-3
            maps.append(vis[ids])
        match=match_anonymous(obs['vertices_xy'],obs['centers_xy'],pv,pc,3.,3.,saturation_radius_px=3.,correct_radius_px=5.)
        pairs=[]
        for kind,m,vis in [('vertex',match.vertices,maps[0]),('center',match.centers,maps[1])]:
            for i,(j,d) in enumerate(zip(m.predicted_indices,m.distances_px)):
                pairs.append(dict(kind=kind,observed_index=i,predicted_index=j,distance_px=d,
                                  visible=None if j is None else bool(vis[j])))
        result.append(dict(rank=c['rank'],candidate_id=c['candidate_id'],point_cost=match.cost_per_observation,
                           hidden_matched=sum(p['visible'] is False for p in pairs),pairs=pairs))
    out=RUN/'p6/visibility_audit_0212.json'
    out.write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(json.dumps(result[:3],indent=2))
    print('all candidate hidden-match counts:',[r['hidden_matched'] for r in result])


if __name__=='__main__':main()
