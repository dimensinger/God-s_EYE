"""Verify saved candidates against observations, without accessing hidden GT."""
import os
for name in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'): os.environ[name]='1'
import argparse,json,time
from pathlib import Path
import numpy as np
from scipy.optimize import linear_sum_assignment
from .common import RUN,load,dump
from .candidate_helpers import state
from .geometry_adapter import geometry
from tools.pose_joint_error.run_p3_baseline import sub_observation
from tools.a192_pose_iou_validation.robust_d4_refine import match_state,project_state
from tools.a192_pose_iou_validation.candidate_visibility import ACTIVE_IMAGE,visibility_masks
from tools.a192_pose_iou_validation.candidate_cover import facelet_descriptor,polygon_match_distance
from tools.top64_uniform_error.solver import _legal

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--folder',required=True);args=parser.parse_args()
    out=RUN/args.folder;rows=load(out/'results.jsonl')
    data=Path(json.loads((RUN/'execution_inputs.json').read_text())['active_data'])
    obs={r['frame_key']:r for r in load(data/'observations.jsonl')}
    failures=[];duplicates=[];total=0;start=time.perf_counter();g=geometry()
    for row in rows:
        key=row['frame_key'];record=obs[key];candidates=row['prediction']['candidates']
        if len(candidates)>16: failures.append(dict(frame_key=key,reason='TOO_MANY_CANDIDATES'))
        assert len(record['observed_rois'])==1
        sub=sub_observation(record,record['observed_rois'][0]);K=np.asarray(sub['K'],float)
        token=ACTIVE_IMAGE.set(tuple(sub['image_size']));projections=[]
        try:
            for rank,c in enumerate(candidates,1):
                total+=1;q=state(c);reasons=[]
                if c['rank']!=rank: reasons.append('RANK_SEQUENCE')
                if not np.isfinite(q).all() or not _legal(dict(q=q),g): reasons.append('INVALID_STATE')
                m=match_state(q,sub['vertices_xy'],sub['centers_xy'],K,g,3.,3.,saturation_radius_px=3.,correct_radius_px=5.)
                if abs(m.cost_per_observation-c['point_cost'])>1e-7: reasons.append('SCORE_MISMATCH')
                if m.vertices.correct_count+m.centers.correct_count!=c['observation_support']: reasons.append('SUPPORT_MISMATCH')
                vv,cc=visibility_masks(q,K,g)
                if any(j is not None and not vis[j] for cm,vis in ((m.vertices,vv),(m.centers,cc)) for j in cm.predicted_indices): reasons.append('HIDDEN_POINT_MATCH')
                if reasons: failures.append(dict(frame_key=key,rank=rank,reasons=reasons))
                projections.append((q,*project_state(q,K,g)))
            for i,(q,v,c) in enumerate(projections):
                for j,(other,ov,oc) in enumerate(projections[:i]):
                    near=True
                    for a,b in ((v,ov),(c,oc)):
                        dist=np.linalg.norm(a[:,None]-b[None,:],axis=2);ii,jj=linear_sum_assignment(dist)
                        if dist[ii,jj].max()>1e-6: near=False;break
                    if near and polygon_match_distance(facelet_descriptor(q,K),facelet_descriptor(other,K))<=1e-6:
                        duplicates.append(dict(frame_key=key,ranks=[j+1,i+1]))
        finally: ACTIVE_IMAGE.reset(token)
    result=dict(frames=len(rows),candidates=total,passed=not failures and not duplicates,
        failures=failures,exact_white_shape_duplicates=duplicates,elapsed_s=time.perf_counter()-start,
        scope='Candidate count, ranks, legality, original point score, visibility, exact white-shape duplicate check')
    dump(out/'observation_audit.json',result);print(json.dumps(result),flush=True)
    if not result['passed']: raise SystemExit(1)
if __name__=='__main__': main()
