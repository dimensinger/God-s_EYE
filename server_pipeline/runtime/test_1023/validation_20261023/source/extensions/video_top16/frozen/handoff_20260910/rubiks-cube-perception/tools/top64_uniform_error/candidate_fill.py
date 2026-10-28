from __future__ import annotations
import time
import cv2
import numpy as np
from scipy.stats import qmc
from tools.a192_pose_iou_validation.robust_d4_matching import match_anonymous
from tools.a192_pose_iou_validation.robust_d4_refine import project_state,match_state
from tools.a192_pose_iou_validation.d4_adapter import _modules
from .profiling import PROFILE

def _rotation(u):
    a,b,c=u
    q=np.array([np.sqrt(1-a)*np.sin(2*np.pi*b),np.sqrt(1-a)*np.cos(2*np.pi*b),
                np.sqrt(a)*np.sin(2*np.pi*c),np.sqrt(a)*np.cos(2*np.pi*c)])
    x,y,z,w=q
    R=np.array([[1-2*(y*y+z*z),2*(x*y-z*w),2*(x*z+y*w)],
                [2*(x*y+z*w),1-2*(x*x+z*z),2*(y*z-x*w)],
                [2*(x*z-y*w),2*(y*z+x*w),1-2*(x*x+y*y)]])
    return cv2.Rodrigues(R)[0].ravel()

def prior_items(vertices,centers,K,image_size,count=1024,start=0):
    """Fixed Sobol camera prior, conditioned only on observed 2-D extent.

    Returns the items for Sobol rows ``[start, count)``.  The sequence is nested
    (``random_base2(m+1)[:2**m]`` equals ``random_base2(m)``), and ``center`` /
    ``z0`` depend only on the observed points, so an incremental call reproduces
    exactly the items a fresh full call would produce, in the same order.
    """
    started=time.perf_counter(); PROFILE["prior_calls"]+=1
    points=np.vstack([x for x in (vertices,centers) if len(x)]) if len(vertices)+len(centers) else np.empty((0,2))
    width,height=image_size
    uv=qmc.Sobol(8,scramble=False).random_base2(int(np.ceil(np.log2(count))))[:count]
    if len(points)>=2 and np.ptp(points,axis=0).max()>0:
        center=np.median(points,axis=0); span=max(np.ptp(np.quantile(points,[.1,.9],axis=0),axis=0).max(),5.)
        z0=np.clip(K[0,0]*3.0/span,4.,40.)
    else: center=np.array([width/2,height/2]); z0=12.
    _,_,geometry=_modules(); items=[]
    for i in range(start,count):
        u=uv[i]
        r=_rotation(u[:3]); z=np.clip(z0*np.exp((u[3]-.5)*1.2),4.,40.)
        pixel=center+(u[4:6]-.5)*(.5 if len(points) else 1.)*np.array([width,height])
        t=np.array([(pixel[0]-K[0,2])*z/K[0,0],(pixel[1]-K[1,2])*z/K[1,1],z])
        q=np.r_[r,t,(u[6:]-.5)*np.pi/2]
        try: pv,pc=project_state(q,K,geometry)
        except Exception: PROFILE["prior_project_failures"]+=1; continue
        match=match_state(q,vertices,centers,K,geometry,3.,3.,saturation_radius_px=3.,correct_radius_px=5.)
        items.append({"q":q,"projected_vertices":pv,"projected_centers":pc,"match":match,
          "cost":match.cost_per_observation,
          "max_residual_px":max(match.vertices.distances_px+match.centers.distances_px,default=np.inf),
          "source":"global_prior","source_key":("prior",i),"refined":False,"nfev":0})
    PROFILE["prior_items"]+=len(items); PROFILE["prior_ms"]+=1000.0*(time.perf_counter()-started)
    return items
