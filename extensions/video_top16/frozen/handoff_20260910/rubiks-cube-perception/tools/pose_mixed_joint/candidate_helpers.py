"""Shared candidate serialization; all arguments are observation-derived."""
import hashlib
import cv2
import numpy as np
from tools.a192_pose_iou_validation.periodic_angles import canonicalize_q_angles
from tools.top64_uniform_error.solver import _select_bounded_diverse_impl

def state(candidate):
    return np.r_[candidate['rvec'],candidate['tvec'],
                 np.radians([candidate['theta1_deg'],candidate['theta2_deg']])]

def serialize(item,rank=1):
    q=np.asarray(item['q'],float);m=item['match']
    return dict(rank=rank,candidate_id=hashlib.sha1(np.ascontiguousarray(q).view(np.uint8)).hexdigest()[:16],
        rvec=q[:3].tolist(),tvec=q[3:6].tolist(),axis='z',
        theta1_deg=float(np.degrees(q[6])),theta2_deg=float(np.degrees(q[7])),
        source=item['source'],observation_support=m.vertices.correct_count+m.centers.correct_count,
        point_cost=float(item['cost']),function_evaluations=int(item.get('nfev',0)),
        source_key=repr(item.get('source_key')))

def select(pool):
    chosen=_select_bounded_diverse_impl(pool,limit=16,score_slots=4,
        separation_px=3.,representative_limit=32,support_slack=1)
    return [serialize(item,i+1) for i,item in enumerate(chosen)]

def middle_shift(q,degrees):
    q=np.array(q,float,copy=True);d=np.radians(degrees)
    q[:3]=cv2.Rodrigues(cv2.Rodrigues(q[:3])[0]@cv2.Rodrigues(np.array([0.,0.,d]))[0])[0].ravel()
    q[6]+=d;q[7]-=d
    return canonicalize_q_angles(q)
