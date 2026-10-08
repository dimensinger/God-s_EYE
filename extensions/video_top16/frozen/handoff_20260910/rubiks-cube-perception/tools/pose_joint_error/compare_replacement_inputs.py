"""Old solver on the three replacement inputs, to separate data/solver gains."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['OMP_NUM_THREADS']='1'
import json
from tools.pose_joint_error.reevaluate_four_conditions import RUN,read
from tools.pose_joint_error.run_visibility_validation import judge,initialize
from tools.pose_joint_error import run_p3_baseline as bridge
from tools.top64_uniform_error.solver import solve_observation


def main():
    initialize()
    out=RUN/'p6/legacy_on_replacements_v1';out.mkdir(exist_ok=False)
    cfg=json.loads((RUN/'p6/middle_refined_full512_v1/config.json').read_text())
    cfg.update(self_visibility=False,record_before_middle=False)
    bridge.solve_one_roi=lambda r,c,*args:solve_observation(r,c)
    ids={'0037','0150','0331'}
    gt={r['frame_key']:r for r in read(RUN/'p2/confirmation/J_empirical_v1/hidden_gt.jsonl')}
    rows=[]
    for obs in read(RUN/'p2/confirmation/J_observed_replacements_v1/observations.jsonl'):
        if obs['frame_key'].split(':')[1] not in ids:continue
        pred=dict(frame_key=obs['frame_key'],**bridge.solve_frame(obs,cfg,None))
        score=judge(gt[obs['frame_key']],pred)
        rows.append(dict(prediction=pred,judge=score))
        print(json.dumps(dict(frame_key=obs['frame_key'],hit=score['top16_hit'])),flush=True)
    (out/'results.json').write_text(json.dumps(rows,indent=2),encoding='utf-8')
    (out/'config.json').write_text(json.dumps(cfg,indent=2),encoding='utf-8')


if __name__=='__main__':main()
