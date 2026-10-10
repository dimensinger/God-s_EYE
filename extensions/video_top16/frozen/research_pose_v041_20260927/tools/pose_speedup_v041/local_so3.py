"""Observation-only local rotation selection around the saved B starts."""
import numpy as np
import cv2
from .coarse import wide_assign
from .refine import candidate,input_points,in_distance_domain
from tools.pose_speedup_v01.surface_guard import SurfaceGuard


def roi_short_side(observation):
    roi=np.asarray(observation['observed_rois'][0]['roi'],float)
    return float(np.min(roi[2:]-roi[:2]))


def rotated(q,axis,degrees):
    """Apply a camera-axis rotation; leave translation and both layer angles fixed."""
    q=np.asarray(q,float)
    turn=np.zeros(3);turn[axis]=np.deg2rad(degrees)
    old=cv2.Rodrigues(q[:3])[0];delta=cv2.Rodrigues(turn)[0]
    result=q.copy();result[:3]=cv2.Rodrigues(delta@old)[0].ravel()
    return result


def choose(observation,starts,cfg,degrees=(5.,10.)):
    """Return exactly one selected local seed per original seed, with no GT access."""
    data,state=input_points(observation)
    if data is None or not len(data['xy']):return [np.asarray(q,float) for q in starts],[]
    guard=SurfaceGuard();settings=cfg['coarse'];chosen=[];reports=[]
    for parent,q in enumerate(starts):
        q=np.asarray(q,float);best=q;best_score=wide_assign(q,data,settings)[0]
        best_axis=None;best_degrees=0.;tested=1
        for amount in degrees:
            for axis in range(3):
                for direction in (-1,1):
                    value=direction*amount;trial=rotated(q,axis,value);tested+=1
                    if not in_distance_domain(trial,cfg) or not guard.valid(candidate(trial),'local_rotation'):continue
                    score=wide_assign(trial,data,settings)[0]
                    if score<best_score-1e-10:
                        best=trial;best_score=score;best_axis=axis;best_degrees=value
        chosen.append(best)
        reports.append(dict(parent=parent,initial_score=wide_assign(q,data,settings)[0],
                            selected_score=best_score,axis=best_axis,degrees=best_degrees,tested=tested))
    return chosen,reports
