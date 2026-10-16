"""Frozen geometry v1, extracted from the completed 2031-seed diagnostic.
No model, pipeline, data loading, network, or execution at import.
Fixed experiment call: lift(q0, H_lift, rounds=3, align_ray=True).
"""
import itertools
import numpy as np
from scipy.spatial.transform import Rotation
VERTICES=np.vstack([np.array(list(itertools.product([-1.5,1.5],[-1.5,1.5],[-.5,.5])))+np.array([0,0,z]) for z in [-1.,0.,1.]])
LAYER=np.repeat([-1.,0.,1.],8)
K=np.array([[1400.,0,960],[0,1400,540],[0,0,1.]])

def verts(q):
 pts=VERTICES.copy();ang=np.where(LAYER>0,-q[6],np.where(LAYER<0,q[7],0));c,s=np.cos(ang),np.sin(ang);x,y=pts[:,:2].T.copy();pts[:,0]=c*x-s*y;pts[:,1]=s*x+c*y;return pts@Rotation.from_rotvec(q[:3]).as_matrix().T

def project(camera,H=np.eye(3)):
 h=camera@(H@K).T;return h[:,:2]/h[:,2:]

def apply(xy,H):
 h=np.c_[xy,np.ones(len(xy))]@H.T;return h[:,:2]/h[:,2:]

def lift(q0,H,rounds=3,align_ray=False):
 q=q0.copy();center=apply(np.array([[160.,160.]]),np.linalg.inv(H))[0];gain=np.sqrt(abs(np.linalg.det(H[:2,:2])));desired=320/(gain*1.5);rotated=verts(q);trace=[]
 for it in range(rounds):
  if align_ray:
   C=between(q0[3:6],q[3:6]);q[:3]=Rotation.from_matrix(C@Rotation.from_rotvec(q0[:3]).as_matrix()).as_rotvec();rotated=verts(q)
  xy=project(rotated+q[3:6]);lo,hi=xy.min(0),xy.max(0);mid=(lo+hi)/2;side=max(hi-lo);before=q.copy();q[3:6]*=side/desired;q[3:5]+=(center-mid)*q[5]/np.array([1400.,1400.]);trace.append({'step':it,'bbox_center_error_before_px':(mid-center).tolist(),'bbox_side_error_before_px':float(side-desired),'q_after':q.tolist()})
 return q,trace

def between(a,b):
 a=a/np.linalg.norm(a);b=b/np.linalg.norm(b);v=np.cross(a,b);c=np.clip(np.dot(a,b),-1,1);s=np.linalg.norm(v)
 if s<1e-15:return np.eye(3)
 return Rotation.from_rotvec(v/s*np.arctan2(s,c)).as_matrix()
