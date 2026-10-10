"""Explicit camera geometry and visible-only templates; coordinates use original length3."""
from .common import *
import numpy as np,cv2
from scipy.spatial.transform import Rotation
from scipy.stats import qmc
from tools.pose_mixed_joint.geometry_adapter import geometry as original_geometry
from tools.a192_pose_iou_validation import candidate_visibility as visibility
from tools.pose_speedup_v02.visibility_prepared import compute

L_REF=3.
def xyz(angles):
    g=original_geometry();return np.vstack((g.get_dynamic_corners('z',*np.degrees(angles)),g.CENTERS_3D))
def project(q,K):
    points=xyz(q[6:8]);camera=points@cv2.Rodrigues(np.asarray(q[:3]))[0].T+q[3:6]
    homogeneous=camera@np.asarray(K).T
    return homogeneous[:,:2]/homogeneous[:,2,None],camera[:,2]
def visible(q,K,image_size,*,scalar=False):
    if image_size is None or len(image_size)!=2 or min(image_size)<=0:raise ValueError('Image size required')
    q=np.asarray(q,float);K=np.asarray(K,float)
    if q.shape!=(8,) or not np.isfinite(q).all():raise ValueError('Invalid state')
    g=original_geometry();args=(tuple(q),tuple(K.ravel()),tuple(image_size),tuple(np.asarray(g.get_dynamic_corners('z',0.,0.)).ravel()),tuple(np.asarray(g.CENTERS_3D).ravel()))
    if scalar:masks=visibility._cached(*args)
    else:masks=compute(*args,dict(states=0,rays=0,triangle_preparations=0,original_triangle_preparations=0))
    return np.concatenate(masks)
def visible_points(q,K,image_size):
    xy,depth=project(q,K);mask=visible(q,K,image_size)
    return np.where(mask[:,None],xy,0.),mask
def ray_rotation(anchor,K):
    n=np.linalg.solve(K,np.r_[anchor,1.]);n/=np.linalg.norm(n);z=np.array([0.,0.,1.]);v=np.cross(n,z);c=n@z
    if c < -1+1e-12:return np.diag([1.,-1.,-1.])
    V=np.array([[0,-v[2],v[1]],[v[2],0,-v[0]],[-v[1],v[0],0]])
    return np.eye(3)+V+V@V/(1+c)
def to_camera(core,anchor,K):
    Q=ray_rotation(anchor,K);R=Q.T@cv2.Rodrigues(np.asarray(core[:3]))[0]
    return np.r_[cv2.Rodrigues(R)[0].ravel(),Q.T@np.array([0.,0.,L_REF*core[3]]),core[4:6]]
def to_core(q,anchor,K):
    Q=ray_rotation(anchor,K)
    return np.r_[cv2.Rodrigues(Q@cv2.Rodrigues(q[:3])[0])[0].ravel(),np.linalg.norm(q[3:6])/L_REF,q[6:8]]
def normalize_rays(points,anchor,K):
    Q=ray_rotation(anchor,K);rays=np.linalg.solve(K,np.c_[points,np.ones(len(points))].T).T@Q.T
    return rays[:,:2]/rays[:,2,None]
def orientations(count,seed):
    assert count>0 and count&(count-1)==0
    u=qmc.Sobol(3,scramble=True,seed=seed).random_base2(int(np.log2(count)))
    quat=np.c_[np.sqrt(1-u[:,0])*np.sin(2*np.pi*u[:,1]),np.sqrt(1-u[:,0])*np.cos(2*np.pi*u[:,1]),
        np.sqrt(u[:,0])*np.sin(2*np.pi*u[:,2]),np.sqrt(u[:,0])*np.cos(2*np.pi*u[:,2])]
    quat*=np.where(quat[:,3:]<0,-1.,1.)
    return Rotation.from_quat(quat).as_rotvec(),quat
def anchors(roi,coefficients=None):
    x,y,right,bottom=roi;w=right-x;h=bottom-y
    if w<=0 or h<=0:raise ValueError('ROI must be nonempty xyxy')
    if coefficients is not None:raise ValueError('v0.4.1 permits only the ROI center')
    center=np.array([x+w/2,y+h/2]);return center[None,:]
