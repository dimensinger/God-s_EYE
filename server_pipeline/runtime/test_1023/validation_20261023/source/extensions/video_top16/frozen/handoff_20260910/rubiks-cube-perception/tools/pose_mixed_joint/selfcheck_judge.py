"""Offline GT-identity self-check and quantitative replay differences."""
import json
from pathlib import Path
import numpy as np
from scipy.optimize import linear_sum_assignment
from .common import DATA,BASE,RUN,load,dump,csv_rows
from .geometry_audit import canonical_gt
from tools.a192_pose_iou_validation.d4_adapter import _modules
from tools.a192_pose_iou_validation.robust_d4_refine import project_state
from tools.pose_joint_error.run_visibility_validation import judge

def state(c):
    return np.r_[c['rvec'],c['tvec'],np.radians([c['theta1_deg'],c['theta2_deg']])]
def distance(a,b):
    result=0.
    for x,y in zip(a,b):
        d=np.linalg.norm(x[:,None]-y[None,:],axis=2);r,c=linear_sum_assignment(d)
        result=max(result,float(d[r,c].max()))
    return result

def main():
    active=Path(json.loads((RUN/'execution_inputs.json').read_text())['active_data'])
    gt={r['frame_key']:r for r in load(active/'hidden_gt.jsonl')}
    keys=json.loads((RUN/'p0/replay12_manifest.json').read_text())['frame_keys']
    identity=[]
    for key in keys:
        q=canonical_gt(gt[key]['scene'])
        c=dict(rank=1,candidate_id='offline_gt_identity',rvec=q[:3].tolist(),tvec=q[3:6].tolist(),
            axis='z',theta1_deg=float(np.degrees(q[6])),theta2_deg=float(np.degrees(q[7])))
        result=judge(gt[key],dict(candidates=[c]));identity.append(result)
    dump(RUN/'p0/gt_identity_judge.json',identity)
    assert all(r['top16_hit'] for r in identity),'GT self-check failed'
    original={r['frame_key']:r for r in load(BASE/'predictions.jsonl')}
    observations={r['frame_key']:r for r in load(DATA/'observations.jsonl')}
    geometry=_modules()[2];rows=[]
    for result in load(RUN/'p0/replay12/predictions.jsonl'):
        k=result['frame_key'];K=np.asarray(observations[k]['K'])
        a=[project_state(state(c),K,geometry) for c in original[k]['candidates']]
        b=[project_state(state(c),K,geometry) for c in result['candidates']]
        d=np.array([[distance(x,y) for y in b] for x in a])
        rr,cc=linear_sum_assignment(d)
        rows.append(dict(frame_key=k,old_count=len(a),new_count=len(b),
            max_assigned_candidate_projection_difference_px=float(d[rr,cc].max()),
            mean_assigned_candidate_projection_difference_px=float(d[rr,cc].mean()),
            reordered=not np.array_equal(rr,cc)))
    csv_rows(RUN/'p0/replay_geometric_differences.csv',rows)
    summary=dict(identity_tests=len(identity),identity_passes=sum(r['top16_hit'] for r in identity),
        replay_max_difference_px=max(r['max_assigned_candidate_projection_difference_px'] for r in rows),
        reordered_frames=sum(r['reordered'] for r in rows))
    dump(RUN/'p0/selfcheck_summary.json',summary);print(json.dumps(summary),flush=True)
if __name__=='__main__': main()
