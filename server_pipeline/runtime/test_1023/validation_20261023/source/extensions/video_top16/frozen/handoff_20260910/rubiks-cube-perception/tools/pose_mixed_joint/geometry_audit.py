"""Offline-only geometry audit; never imported by online candidate generation."""
import itertools, json
import numpy as np
import cv2
from scipy.optimize import linear_sum_assignment
from .common import DATA, RUN, load, dump, csv_rows
from tools.pose_joint_error.reevaluate_four_conditions import ROTATIONS
from tools.a192_pose_iou_validation.d4_adapter import _modules
from tools.a192_pose_iou_validation.robust_d4_refine import project_state
from tools.a192_pose_iou_validation.candidate_visibility import ACTIVE_IMAGE, visibility_masks

def canonical_gt(g):
    axis='xyz'.index(g['axis'] or 'z')
    sym=next(s for s in ROTATIONS if s[axis,2]>.5)
    R=cv2.Rodrigues(np.asarray(g['rvec_gt'],float))[0]
    return np.r_[cv2.Rodrigues(R@sym)[0].ravel(),g['tvec_gt'],
                 np.radians([g['theta1_deg'],g['theta2_deg']])]

def mappings(g, q, geometry):
    result=[]; max_error=0.
    for projected, expected in zip(project_state(q,np.asarray(g['K']),geometry),
                                   (g['corners_xy'],g['centers_xy'])):
        d=np.linalg.norm(projected[:,None]-np.asarray(expected)[None,:],axis=2)
        rr,cc=linear_sum_assignment(d)
        max_error=max(max_error,float(d[rr,cc].max()))
        inverse=np.empty(len(cc),int); inverse[cc]=rr; result.append(inverse)
    return result,max_error

def main(data=DATA, output=RUN/"p0"):
    geometry=_modules()[2]; rows=[]; hidden=load(data/'hidden_gt.jsonl')
    for record in hidden:
        g=record['scene']; q=canonical_gt(g); K=np.asarray(g['K'],float)
        maps,error=mappings(g,q,geometry)
        token=ACTIVE_IMAGE.set((g['width'],g['height']))
        try: masks=visibility_masks(q,K,geometry)
        finally: ACTIVE_IMAGE.reset(token)
        conflicts=[]
        for kind,original,mp,visible in zip(('vertex','center'),
                (g['visible_corners'],g['visible_centers']),maps,masks):
            for i in np.flatnonzero(original):
                if not visible[mp[i]]: conflicts.append((kind,int(i)))
        rows.append(dict(frame_key=record['frame_key'],axis=g['axis'],
            max_projection_error_px=error,retained_visibility_conflicts=len(conflicts),
            conflict_points=str(conflicts)))
    csv_rows(output/'geometry_audit.csv',rows)
    summary=dict(frames=len(rows),max_projection_error_px=max(r['max_projection_error_px'] for r in rows),
        conflict_frames=sum(r['retained_visibility_conflicts']>0 for r in rows),
        conflict_points=sum(r['retained_visibility_conflicts'] for r in rows),
        conflicting_frames=[r['frame_key'] for r in rows if r['retained_visibility_conflicts']],
        interpretation='Only retained GT-visible points hidden by solver count as conflicts; suppressed points do not.')
    dump(output/'geometry_summary.json',summary)
    print(json.dumps(summary),flush=True)
if __name__=='__main__': main()
