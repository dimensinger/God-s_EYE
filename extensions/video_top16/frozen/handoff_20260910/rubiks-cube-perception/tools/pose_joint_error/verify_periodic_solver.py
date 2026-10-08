"""Two complete solver replays, legacy vs corrected angle handling."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['OMP_NUM_THREADS']='1'
import json
import numpy as np
from tools.pose_joint_error.reevaluate_four_conditions import RUN,ROOT,read,evaluate
from tools.pose_joint_error.run_p3_baseline import sub_observation
from tools.top64_uniform_error.solver import solve_observation
from tools.a192_pose_iou_validation.d4_adapter import _modules

def main():
    out=RUN/'p6/periodic_angle_solver_replay_v2';out.mkdir(exist_ok=False)
    obs={r['frame_key']:r for r in read(RUN/'p2/confirmation/J_empirical_v1/observations.jsonl')}
    gt={r['frame_key']:r for r in read(RUN/'p2/confirmation/J_empirical_v1/hidden_gt.jsonl')}
    old={r['frame_key']:r for r in read(RUN/'p6/judge_continuous_iou_all16_v2/rows.jsonl')}
    cfg=json.loads((ROOT/'configs/pose/top64_uniform_error/balanced.json').read_text())
    cfg['enable_middle_center_refine']=False
    _modules()
    rows=[]
    for number in ['0000','0465']:
        key=f'confirmation:{number}:J_empirical_v1';o=obs[key]
        boxes=o.get('observed_rois')
        assert boxes is None or len(boxes)==1
        record=sub_observation(o,boxes[0]) if boxes else o
        for periodic in [False,True]:
            result=solve_observation(record,dict(cfg,periodic_angles=periodic))
            assert all(max(abs(c['theta1_deg']),abs(c['theta2_deg']))<=45+1e-8 for c in result['candidates'])
            result['frame_key']=key
            (out/f'{number}_{periodic}_predictions.json').write_text(json.dumps(result),encoding='utf-8')
            score=evaluate((gt[key],result,old[key]))
            (out/f'{number}_{periodic}_judge.json').write_text(json.dumps(score),encoding='utf-8')
            row=dict(frame_key=key,periodic_angles=periodic,total_ms=result['timings']['total_ms'],refine_ms=result['timings']['refine_ms'],work_counts=result['work_counts'],candidates=len(result['candidates']),top16_hit=score['top16_hit'])
            rows.append(row);print(json.dumps(row),flush=True)
    (out/'summary.json').write_text(json.dumps(rows,indent=2),encoding='utf-8')

if __name__=='__main__':main()
