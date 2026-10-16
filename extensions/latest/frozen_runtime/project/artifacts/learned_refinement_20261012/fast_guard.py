"""Exact outer cuboid support of each gapless rigid layer (24 vertices).
Each layer is a filled3x3x1 slab: extrema of positive-depth perspective lie at
its eight corners. This is not an approximate reduced white-model evaluator.
"""
import itertools
import numpy as np
from fast_geometry_kernel import _rotation as fast_rotation
LAYER=np.repeat([-1.,0.,1.],8)
VERTICES=np.vstack([np.array(list(itertools.product([-1.5,1.5],[-1.5,1.5],[-.5,.5])))+np.array([0,0,z]) for z in [-1.,0.,1.]])
def bbox_q(q,K):
    pts=VERTICES.copy();ang=np.where(LAYER>0,-q[6],np.where(LAYER<0,q[7],0));c,s=np.cos(ang),np.sin(ang);x,y=pts[:,:2].T.copy();pts[:,0]=c*x-s*y;pts[:,1]=s*x+c*y
    cam=pts@fast_rotation(q[:3]).T+q[3:6];depth=cam[:,2].min()*(56/3)
    if depth<=1e-6:return None,depth
    h=cam@K.T;xy=h[:,:2]/h[:,2:];return np.r_[xy.min(0),xy.max(0)],depth

def guard_q(q,K):
    if not np.isfinite(q).all() or np.any(q[6:]<0) or np.any(q[6:]>np.pi/2):return False
    box,depth=bbox_q(q,K)
    if box is None:return False
    return bool(min(box[0]-192,box[1]-108,1728-box[2],972-box[3])>1e-6)

# Same 24 vertices and strict boundary inequalities, eliminating Python dispatch.
from numba import njit
@njit(cache=True,fastmath=False)
def guard_q_compiled(q,K):
    for j in range(8):
        if not np.isfinite(q[j]):return False
    if q[6]<0 or q[7]<0 or q[6]>np.pi/2 or q[7]>np.pi/2:return False
    R=fast_rotation(q[:3]);ct=np.cos(-q[6]);st=np.sin(-q[6]);cb=np.cos(q[7]);sb=np.sin(q[7])
    for i in range(24):
        x,y,z=VERTICES[i,0],VERTICES[i,1],VERTICES[i,2]
        if LAYER[i]>0:xx=ct*x-st*y;yy=st*x+ct*y
        elif LAYER[i]<0:xx=cb*x-sb*y;yy=sb*x+cb*y
        else:xx=x;yy=y
        X=R[0,0]*xx+R[0,1]*yy+R[0,2]*z+q[3]
        Y=R[1,0]*xx+R[1,1]*yy+R[1,2]*z+q[4]
        Z=R[2,0]*xx+R[2,1]*yy+R[2,2]*z+q[5]
        if Z*(56/3)<=1e-6:return False
        u=(K[0,0]*X+K[0,1]*Y+K[0,2]*Z)/Z
        v=(K[1,0]*X+K[1,1]*Y+K[1,2]*Z)/Z
        if min(u-192.,v-108.,1728.-u,972.-v)<=1e-6:return False
    return True
