"""Read-only diagnosis of saved failure candidates; GT used only for diagnosis."""
import json
from collections import Counter
import numpy as np
import cv2
from scipy.optimize import linear_sum_assignment
from tools.pose_joint_error.reevaluate_four_conditions import RUN, read, ROTATIONS
from tools.a192_pose_iou_validation.robust_d4_matching import match_anonymous
from tools.a192_pose_iou_validation.robust_d4_refine import project_state, match_state
from tools.a192_pose_iou_validation.candidate_visibility import ACTIVE_IMAGE
from tools.a192_pose_iou_validation.d4_adapter import _modules


def main():
    root=RUN/'p6/visibility_full512_v1'
    pred={x['frame_key']:x for x in read(root/'predictions.jsonl')}
    obs={x['frame_key']:x for x in read(RUN/'p2/confirmation/J_observed_replacements_v1/observations.jsonl')}
    gt={x['frame_key']:x['scene'] for x in read(RUN/'p2/confirmation/J_observed_replacements_v1/hidden_gt.jsonl')}
    metrics=json.loads((RUN/'figures/visibility19_failures_v1/diagnostic_metrics.json').read_text())
    geometry=_modules()[2]
    rows=[]
    for measured in metrics:
        key=measured['frame_key'];p=pred[key];o=obs[key];g=gt[key]
        K=np.asarray(g['K']);token=ACTIVE_IMAGE.set(tuple(o['image_size']))
        axis='xyz'.index(g['axis'] or 'z')
        sym=next(s for s in ROTATIONS if s[axis,2]>.5)
        rg=cv2.Rodrigues(np.asarray(g['rvec_gt']))[0]
        qgt=np.r_[cv2.Rodrigues(rg@sym)[0].ravel(),g['tvec_gt'],np.radians([g['theta1_deg'],g['theta2_deg']])]
        for projected,expected in zip(project_state(qgt,K,geometry),(g['corners_xy'],g['centers_xy'])):
            d=np.linalg.norm(projected[:,None]-np.asarray(expected)[None,:],axis=2)
            assert d.min(1).max()<1e-3
        rois=[]
        for roi in o['observed_rois']:
            v=[x['xy_full'] for x in roi['points']['vertex']]
            c=[x['xy_full'] for x in roi['points']['center']]
            m=match_anonymous(v,c,g['corners_xy'],g['centers_xy'],3.,3.,saturation_radius_px=3.,correct_radius_px=5.,vertex_visible=g['visible_corners'],center_visible=g['visible_centers'])
            actual=match_state(qgt,v,c,K,geometry,3.,3.,saturation_radius_px=3.,correct_radius_px=5.)
            rois.append(dict(vertices=v,centers=c,role=roi['role'],gt_support=m.vertices.correct_count+m.centers.correct_count,gt_cost=m.cost_per_observation,solver_gt_support=actual.vertices.correct_count+actual.centers.correct_count,solver_gt_cost=actual.cost_per_observation,gt_vertex_distances=m.vertices.distances_px,gt_center_distances=m.centers.distances_px,gt_vertex_assignment=m.vertices.predicted_indices,gt_center_assignment=m.centers.predicted_indices))
        candidates=[];projections=[]
        for candidate,metric in zip(p['candidates'],measured['candidates']):
            assert candidate['candidate_id']==metric['candidate_id']
            q=np.r_[candidate['rvec'],candidate['tvec'],np.radians([candidate['theta1_deg'],candidate['theta2_deg']])]
            projections.append(project_state(q,K,geometry))
            mm=[match_state(q,r['vertices'],r['centers'],K,geometry,3.,3.,saturation_radius_px=3.,correct_radius_px=5.) for r in rois]
            matching=[i for i,m in enumerate(mm) if abs(m.cost_per_observation-candidate['point_cost'])<1e-7 and m.vertices.correct_count+m.centers.correct_count==candidate['observation_support']]
            assert matching,(key,candidate['rank'])
            ri=matching[0];m=mm[ri]
            bad=[x for x in metric['pairs'] if x['coverage']<.5-1e-9]
            candidates.append(dict(rank=candidate['rank'],support=candidate['observation_support'],cost=candidate['point_cost'],roi_index=ri,source=candidate['source'],vertex_distances=m.vertices.distances_px,center_distances=m.centers.distances_px,bbox_difference=metric['bbox_relative_difference'],bbox_pass=metric['bbox_pass'],minimum_coverage=metric['min_coverage'],bad_facelets=bad,evaluated_facelets=len(metric['pairs'])))
        # Anonymous set distance, maximum assigned-point displacement, in full-image pixels.
        distances=np.zeros((16,16))
        for i in range(16):
            for j in range(i):
                ds=[]
                for a,b in zip(projections[i],projections[j]):
                    d=np.linalg.norm(a[:,None]-b[None,:],axis=2);rr,cc=linear_sum_assignment(d);ds.append(float(d[rr,cc].max()))
                distances[i,j]=distances[j,i]=max(ds)
        representatives=[]
        for i in range(16):
            if all(distances[i,j]>5 for j in representatives):representatives.append(i)
        passing_bbox=[x for x in candidates if x['bbox_pass']]
        best=max(passing_bbox or candidates,key=lambda x:x['minimum_coverage'])
        row=dict(frame=key.split(':')[1],gt_visible_vertices=sum(g['visible_corners']),gt_visible_centers=sum(g['visible_centers']),rois=rois,candidates=candidates,bbox_pass_count=len(passing_bbox),best_coverage_rank=best['rank'],best_coverage=best['minimum_coverage'],best_coverage_bad_count=len(best['bad_facelets']),best_coverage_bad_angles=[x['gt_angle_deg'] for x in best['bad_facelets']],projection_groups_at_5px=len(representatives),max_pairwise_projection_distance=float(distances.max()),source_counts=dict(Counter(c['source'] for c in p['candidates'])),work_counts=p['work_counts'],generation=p['generation'])
        rows.append(row);ACTIVE_IMAGE.reset(token)
        top=candidates[0];r=rois[top['roi_index']]
        print(row['frame'],f"obs={len(r['vertices'])}v{len(r['centers'])}c GTvisible={row['gt_visible_vertices']}v{row['gt_visible_centers']}c",f"supportGT/top={r['gt_support']}/{top['support']} costGT/top={r['gt_cost']:.3f}/{top['cost']:.3f}",f"bbox={len(passing_bbox)} cov={row['best_coverage']:.3f} bad={row['best_coverage_bad_count']} groups5={len(representatives)}",flush=True)
    out=RUN/'p6/visibility19_analysis_v1';out.mkdir(exist_ok=True)
    (out/'diagnostics.json').write_text(json.dumps(rows,indent=2),encoding='utf-8')


if __name__=='__main__':main()
