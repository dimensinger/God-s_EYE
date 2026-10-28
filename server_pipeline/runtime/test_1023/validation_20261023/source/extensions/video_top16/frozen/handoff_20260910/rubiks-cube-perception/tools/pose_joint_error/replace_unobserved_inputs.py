"""Replace only all-empty inputs, using the frozen empirical error generator.

Accept replacement on the presence of observations, never solver outcome.
Keep the original geometry and archive the source IDs and fixed random seeds.
"""
import copy,json
import numpy as np
from tools.pose_joint_error.reevaluate_four_conditions import RUN,read
from tools.pose_joint_error.build_p2_simulation import build_scene_rows,matched_record_pools,SPLITS,write_jsonl


def main():
    out=RUN/'p2/confirmation/J_observed_replacements_v1';out.mkdir(exist_ok=False)
    obs=read(RUN/'p2/confirmation/J_empirical_v1/observations.jsonl')
    gt=read(RUN/'p2/confirmation/J_empirical_v1/hidden_gt.jsonl');gt_by={r['frame_key']:r for r in gt}
    frames=read(RUN/'p1/frame_error_bank.jsonl')
    # Condition the donor population on observed localization/points, while
    # retaining the source confirmation partition and all empirical error types.
    donors=[f for f in frames if f.get('split')=='confirmation' and f.get('predicted_boxes') and f.get('predicted_point_count',0)>0]
    assert donors
    pools=matched_record_pools(frames)
    new=copy.deepcopy(obs);records=[]
    for i,row in enumerate(obs):
        if row['observed_rois'] or row['vertices_xy'] or row['centers_xy']:continue
        key=row['frame_key'];number=int(key.split(':')[1]);original=gt_by[key]['scene']
        for attempt in range(100):
            cfg=dict(SPLITS['confirmation'],count=1,geometry_seed=SPLITS['confirmation']['geometry_seed']+number,
                     disturbance_seed=2026092222+number*100+attempt)
            generated,hidden,migration=build_scene_rows('confirmation',cfg,donors,*pools)
            replacement=generated['J_empirical_v1'][0]
            if not replacement['observed_rois'] or not (replacement['vertices_xy'] or replacement['centers_xy']):continue
            scene=hidden['J_empirical_v1'][0]['scene']
            for field in ['rvec_gt','tvec_gt','theta1_deg','theta2_deg']:
                np.testing.assert_allclose(scene[field],original[field],rtol=0,atol=1e-10)
            assert scene['axis']==original['axis']
            replacement['frame_key']=key;new[i]=replacement
            variants={}
            for group,items in generated.items():
                variants[group]=items[0];variants[group]['frame_key']=key
            records.append(dict(frame_key=key,attempts=attempt+1,config=cfg,migration=migration[0],variants=variants,
                vertex_count=len(replacement['vertices_xy']),center_count=len(replacement['centers_xy']),roi_count=len(replacement['observed_rois'])))
            break
        else:raise RuntimeError('No nonempty observation produced')
    assert len(records)==3
    assert all(a==b for a,b in zip(obs,new) if a['observed_rois'] or a['vertices_xy'] or a['centers_xy'])
    write_jsonl(out/'observations.jsonl',new);write_jsonl(out/'hidden_gt.jsonl',gt)
    write_jsonl(out/'replacement_records.jsonl',records)
    summary=dict(total=512,unchanged=509,replacements=[{k:r[k] for k in ['frame_key','attempts','vertex_count','center_count','roi_count']} for r in records],
       donor_count=len(donors),source='original frozen full-frame empirical error generator',
       acceptance='Nonempty ROI and at least one point only; no solver or GT acceptance used.',
       condition='Joint empirical errors conditional on nonempty localization and points for the three replacements; other 509 unchanged.')
    (out/'summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
    print(json.dumps(summary),flush=True)


if __name__=='__main__':main()
