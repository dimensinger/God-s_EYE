"""Reproduce saved point-only observability checks; never execute a network."""
from pathlib import Path
from collections import Counter
import json
import cv2
import numpy as np
from tools.pose_mixed_joint.geometry_adapter import geometry, raw_jacobian
from tools.pose_speedup_v031.phase01 import common_axis_state, write
from tools.a192_pose_iou_validation.robust_d4_refine import project_state
ROOT=Path(__file__).resolve().parents[2]
OLD=ROOT/'artifacts/pose_speedup_v031/20260926_run001'
RUN=ROOT/'artifacts/pose_speedup_v032/20260926_run001'

def inspect_observation_constraints(i,truth,labels,mask,parent_hit):
    q,_=common_axis_state(truth['scene'])
    K=np.asarray(truth['scene']['K'],float)
    labels=labels[mask]
    slots=labels[(labels>=0)&(labels<14)].astype(int)
    vids=slots[slots<8]; cids=slots[slots>=8]-8; g=geometry()
    J=raw_jacobian(q,K,vids,cids,sigma=3.)
    norm=float(np.linalg.norm(J,2)) if J.size else 0.
    tolerance=max(1e-8,norm*1e-6)
    U,sp,_=np.linalg.svd(J[:,:6],full_matrices=False)
    pose_rank=int((sp>tolerance).sum()); basis=U[:,:pose_rank]
    remainder=J[:,6:]-basis@(basis.T@J[:,6:])
    sa=np.linalg.svd(remainder,compute_uv=False)
    full_s=np.linalg.svd(J,compute_uv=False)
    base=np.vstack(project_state(q,K,g))
    side_centers=[int(k) for k in cids if abs(g.CENTERS_3D[k,2])<1e-8]
    changes=[]
    for degrees in (-10.,10.):
        delta=np.radians(degrees); changed=q.copy()
        R=cv2.Rodrigues(q[:3])[0]@cv2.Rodrigues(np.array([0.,0.,delta]))[0]
        changed[:3]=cv2.Rodrigues(R)[0].ravel()
        changed[6]+=delta; changed[7]-=delta
        shifted=np.vstack(project_state(changed,K,g))
        distance=np.linalg.norm(shifted-base,axis=1)
        changes.append(dict(delta_deg=degrees,max_all_corner_change_px=float(distance[:8].max()),
            max_observed_change_px=float(distance[slots].max()) if len(slots) else None,
            max_all_center_change_px=float(distance[8:].max()),shifted_state=changed.tolist()))
    return dict(frame_index=i,frame_key=truth['frame_key'],matched_points=len(slots),
        observed_vertex_slots=vids.tolist(),observed_center_slots=cids.tolist(),
        observed_side_centers=side_centers,excluded_extras=int((labels==14).sum()),
        parent_top16=parent_hit,true_state=q.tolist(),jacobian_shape=list(J.shape),
        jacobian_norm=norm,rank_tolerance=tolerance,pose_rank=pose_rank,
        full_rank=int((full_s>tolerance).sum()),independent_angle_rank=int((sa>tolerance).sum()),
        angle_residual_singular_values=sa.tolist(),compensation_checks=changes,offline_diagnostic=True)

def records(path):
    return [json.loads(s) for s in path.read_text(encoding='utf-8').splitlines() if s.strip()]

def main():
    truth=records(OLD/'phase03/tune256/hidden_gt.jsonl')
    flow=records(RUN/'phase01/candidate_flow.jsonl')
    with np.load(OLD/'phase04/C0/tune.npz',allow_pickle=False) as d: labels=d['Y'].copy()
    with np.load(OLD/'phase04/C1/tune.npz',allow_pickle=False) as d: mask=d['mask'].copy()
    expected=json.loads((RUN/'phase00/observation_constraint_checks.json').read_text(encoding='utf-8'))
    rows=[inspect_observation_constraints(i,truth[i],labels[i],mask[i],flow[i]['parent_judgment']['top16']) for i in range(64)]
    for actual,old in zip(rows,expected['frames']):
        for key in ('frame_index','observed_vertex_slots','observed_center_slots','independent_angle_rank','full_rank','pose_rank'):
            assert actual[key]==old[key],(actual['frame_index'],key)
        assert np.allclose(actual['angle_residual_singular_values'],old['angle_residual_singular_values'],atol=1e-8,rtol=1e-8)
        for change in actual['compensation_checks']:
            assert change['max_all_corner_change_px']<1e-7
            if not actual['observed_side_centers'] and actual['matched_points']:
                assert change['max_observed_change_px']<1e-7
    report=dict(frames=64,all_recorded_ranks_reproduced=True,all_angle_singular_values_reproduced=True,
        outer_corner_invariance_verified=True,network_executed=False,holdout192_read=False)
    write(RUN/'phase00/observation_constraint_reproduction.json',report)
    print('REPRODUCED',json.dumps(report),flush=True)

if __name__=='__main__':
    main()
