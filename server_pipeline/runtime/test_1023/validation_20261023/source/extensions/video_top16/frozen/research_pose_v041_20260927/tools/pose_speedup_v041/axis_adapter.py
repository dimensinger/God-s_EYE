"""Offline-only conversion of a scene's active-axis representation to the z library."""
import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment
from core.utils.cube_model import get_dynamic_corners, CENTERS_3D
from .geometry import xyz, project

_AXIS_ROT = {'z':(0.,0.,0.), 'x':(0.,np.pi/2,0.), 'y':(-np.pi/2,0.,0.), None:(0.,0.,0.)}

def scene_as_z(scene):
    axis=scene['axis']
    if axis not in _AXIS_ROT:raise ValueError(f'Unsupported GT axis {axis}')
    angle=np.radians([scene['theta1_deg'],scene['theta2_deg']])
    if axis is None and np.any(angle!=0):raise ValueError('No active axis with nonzero layer angle')
    S=cv2.Rodrigues(np.asarray(_AXIS_ROT[axis],float))[0]
    R=cv2.Rodrigues(np.asarray(scene['rvec_gt'],float))[0]@S
    return np.r_[cv2.Rodrigues(R)[0].ravel(),scene['tvec_gt'],angle]

def check_scene_geometry(scene):
    q=scene_as_z(scene);K=np.asarray(scene['K'],float)
    camera_xy,_=project(q,K)
    for begin,end,key in [(0,8,'corners_xy'),(8,14,'centers_xy')]:
        target=np.asarray(scene[key],float);distance=np.linalg.norm(camera_xy[begin:end,None,:]-target[None,:,:],axis=-1)
        rows,cols=linear_sum_assignment(distance)
        if distance[rows,cols].max()>1e-6:return False,float(distance[rows,cols].max())
    return True,0.
