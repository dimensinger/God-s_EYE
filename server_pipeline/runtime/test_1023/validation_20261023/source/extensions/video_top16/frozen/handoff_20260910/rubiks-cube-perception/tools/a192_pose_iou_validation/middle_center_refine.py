"""Bounded center-only correction with fixed correspondences and 3px plateau.

For R'=R Rz(d), a'=a+d, b'=b-d, the two outer layers remain
fixed. Only middle-layer orientation and off-axis centers change.
Caller must re-match all observations and keep original hypotheses.
"""
import cv2
import numpy as np
from scipy.optimize import minimize_scalar
from .periodic_angles import canonicalize_q_angles
from .candidate_visibility import ACTIVE_IMAGE,visibility_masks

def refine_middle(q,centers,K,geometry,center_match,*,radius_deg=45.,grid_count=37):
    q=np.asarray(q,dtype=float)
    indices=[(i,j) for i,j in enumerate(center_match.predicted_indices) if j is not None]
    if not indices:return None
    obs_ids,model_ids=np.array(indices).T
    model=np.asarray(geometry.CENTERS_3D)[model_ids]
    residuals=np.asarray(center_match.distances_px)[obs_ids]
    side=np.linalg.norm(model[:,:2],axis=1)>1e-9
    if not np.any(side & (residuals>3.) & (residuals<=15.)):return None
    observed=np.asarray(centers)[obs_ids]
    R=cv2.Rodrigues(q[:3])[0]
    calls=0
    def costs(ds):
        nonlocal calls
        ds=np.atleast_1d(ds);calls+=len(ds)
        c=np.cos(ds)[:,None];s=np.sin(ds)[:,None]
        rotated=np.empty((len(ds),len(model),3))
        rotated[:,:,0]=c*model[:,0]-s*model[:,1]
        rotated[:,:,1]=s*model[:,0]+c*model[:,1]
        rotated[:,:,2]=model[:,2]
        xyz=rotated@R.T+q[3:6]
        homogeneous=xyz@np.asarray(K).T
        xy=homogeneous[:,:,:2]/homogeneous[:,:,2:]
        z=np.maximum(np.linalg.norm(xy-observed,axis=2)-3.,0.)/3.
        result=np.sum(np.where(z<=2.,.5*z*z,2.*(z-1.)),axis=1)
        result[np.any(xyz[:,:,2]<=0,axis=1)]=np.inf
        if ACTIVE_IMAGE.get() is not None:
            for i,d in enumerate(ds):
                state=q.copy()
                state[:3]=cv2.Rodrigues(R@_rz(d))[0].ravel()
                state[6]+=d;state[7]-=d
                _,visible=visibility_masks(state,K,geometry)
                if not np.all(visible[model_ids]):result[i]=np.inf
        return result
    grid=np.linspace(-np.radians(radius_deg),np.radians(radius_deg),grid_count)
    values=costs(grid);i=int(np.argmin(values));zero=float(costs([0.])[0])
    if not np.isfinite(values[i]) or values[i]>=zero-1e-9:return None
    result=minimize_scalar(lambda d:float(costs([d])[0]),bounds=(grid[max(0,i-1)],grid[min(grid_count-1,i+1)]),method='bounded',options={'maxiter':20,'xatol':1e-5})
    value,delta=min([(values[i],grid[i]),(result.fun,result.x)],key=lambda x:(x[0],abs(x[1])))
    if value>=zero-1e-9:return None
    new=q.copy();new[:3]=cv2.Rodrigues(R@cv2.Rodrigues(np.array([0.,0.,delta]))[0])[0].ravel()
    new[6]+=delta;new[7]-=delta
    return dict(q=canonicalize_q_angles(new),delta_deg=float(np.degrees(delta)),evaluations=calls)

def _rz(angle):
    return cv2.Rodrigues(np.array([0.,0.,angle]))[0]
