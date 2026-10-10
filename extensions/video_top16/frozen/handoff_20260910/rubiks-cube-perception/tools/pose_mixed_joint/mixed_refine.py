"""Bounded mixed-point refinement with the existing 3px plateau and visibility."""
import cv2
import numpy as np
from scipy.optimize import least_squares
from .geometry_adapter import geometry,SCALES,raw_jacobian,full_spectrum
from tools.a192_pose_iou_validation.robust_d4_refine import match_state
from tools.a192_pose_iou_validation.candidate_visibility import ACTIVE_IMAGE,visibility_masks
from tools.a192_pose_iou_validation.periodic_angles import canonicalize_q_angles

def project_with_jacobian(q,K):
    q=np.asarray(q,float);g=geometry();R=cv2.Rodrigues(q[:3])[0]
    X=np.vstack((g.get_dynamic_corners('z',*np.degrees(q[6:])),g.CENTERS_3D))
    Y=X@R.T+q[3:6]
    if not np.isfinite(Y).all() or np.any(Y[:,2]<=1e-6): raise ValueError('NONPOSITIVE_DEPTH')
    xy,j=cv2.projectPoints(X,q[:3],q[3:6],K,None)
    J=np.zeros((14,2,8));J[:,:,:6]=j[:,:6].reshape(14,2,6)
    D=np.zeros((14,2,3));z=Y[:,2]
    D[:,0,0]=K[0,0]/z;D[:,1,1]=K[1,1]/z
    D[:,0,2]=-K[0,0]*Y[:,0]/z**2;D[:,1,2]=-K[1,1]*Y[:,1]/z**2
    for col,side in ((6,1),(7,-1)):
        dX=np.zeros((14,3));ids=np.flatnonzero(X[:8,2]*side>0)
        dX[ids,0]=side*X[ids,1];dX[ids,1]=-side*X[ids,0]
        J[:,:,col]=np.einsum('nij,nj->ni',D,dX@R.T)
    return xy.reshape(14,2),J

def plateau_vector_jacobian(delta):
    delta=np.asarray(delta,float);d=float(np.linalg.norm(delta))
    if d<=3.: return np.zeros(2),np.zeros((2,2))
    z=(d-3.)/3.;rho=.5*z*z if z<=2. else 2.*(z-1.)
    b=np.sqrt(2.*rho);derivative=min(z,2.)/(3.*b)
    factor=b/d
    J=factor*np.eye(2)+(derivative/d**2-b/d**3)*np.outer(delta,delta)
    return factor*delta,J

def support(match):
    return match.vertices.correct_count+match.centers.correct_count

def refine_mixed_state(q0,vertices,centers,K,image_size,*,max_outer=2,max_nfev=8):
    if not (1<=max_outer<=3 and 1<=max_nfev<=20): raise ValueError('Refinement work limit')
    q=np.asarray(q0,float).copy();K=np.asarray(K,float)
    v=np.asarray(vertices,float).reshape(-1,2);c=np.asarray(centers,float).reshape(-1,2)
    if q.shape!=(8,) or K.shape!=(3,3) or not all(np.isfinite(a).all() for a in (q,K,v,c)):
        raise ValueError('Nonfinite or malformed pose/observation')
    if abs(K[0,1])+abs(K[1,0])+np.linalg.norm(K[2]-[0,0,1])>1e-10:
        raise ValueError('Analytic derivative expects standard zero-skew camera matrix')
    if not len(v)+len(c):
        return dict(q=q,legal=False,observed=False,changed=False,rank=0,objective_evaluations=0,
                    match_calls=0,reason='UNOBSERVED')
    project_with_jacobian(q,K)
    token=ACTIVE_IMAGE.set(tuple(image_size));g=geometry();calls=[0];match_calls=[0]
    def rematch(state):
        match_calls[0]+=1
        return match_state(state,v,c,K,g,3.,3.,saturation_radius_px=3.,correct_radius_px=5.)
    try:
        initial=rematch(q);current=initial;converged=False;outer_count=0
        for outer in range(max_outer):
            outer_count+=1;indices=[];observed=[]
            for points,cm,offset in ((v,current.vertices,0),(c,current.centers,8)):
                for point,index in zip(points,cm.predicted_indices):
                    if index is not None: indices.append(index+offset);observed.append(point)
            if not indices: break
            ids=np.asarray(indices,int);target=np.asarray(observed,float);cache={}
            def evaluate(state):
                key=np.asarray(state).tobytes()
                if key in cache: return cache[key]
                calls[0]+=1
                try:
                    xy,J=project_with_jacobian(state,K);vv,cc=visibility_masks(state,K,g)
                    visible=np.r_[vv,cc];res=[];jac=[]
                    for index,point in zip(ids,target):
                        if not visible[index]: res.extend([4.,0.]);jac.extend(np.zeros((2,8)));continue
                        r,D=plateau_vector_jacobian(xy[index]-point)
                        res.extend(r);jac.extend(D@J[index])
                    result=(np.asarray(res),np.asarray(jac))
                except (ValueError,FloatingPointError):
                    result=(np.full(2*len(ids),1e3),np.zeros((2*len(ids),8)))
                cache[key]=result
                return result
            lower=np.array([-4*np.pi]*3+[-100.,-100.,.05]+[-np.inf]*2)
            upper=np.array([4*np.pi]*3+[100.,100.,100.]+[np.inf]*2)
            if np.any(q<=lower) or np.any(q>=upper): break
            result=least_squares(lambda x:evaluate(x)[0],q,jac=lambda x:evaluate(x)[1],
                bounds=(lower,upper),x_scale=SCALES,max_nfev=max_nfev,
                ftol=1e-8,xtol=1e-8,gtol=1e-8)
            converged=bool(result.success);proposal=canonicalize_q_angles(result.x)
            try: project_with_jacobian(proposal,K)
            except ValueError: break
            updated=rematch(proposal)
            acceptable=(support(updated)>=support(current) and
                updated.cost_per_observation<=current.cost_per_observation+1e-10)
            improved=(support(updated)>support(current) or
                updated.cost_per_observation<current.cost_per_observation-1e-9)
            if not acceptable or not improved: break
            q=proposal;current=updated
        vids=[j for j,ok in zip(current.vertices.predicted_indices,current.vertices.correct_flags) if j is not None and ok]
        cids=[j for j,ok in zip(current.centers.predicted_indices,current.centers.correct_flags) if j is not None and ok]
        _,_,rank=full_spectrum(raw_jacobian(q,K,vids,cids))
        assert calls[0]<=max_outer*max_nfev,'Unexpected residual evaluation count'
        return dict(q=q,match=current,legal=True,observed=True,
            changed=not np.array_equal(q,np.asarray(q0)),rank=rank,converged=converged,
            initial_support=support(initial),support=support(current),
            initial_cost=float(initial.cost_per_observation),cost=float(current.cost_per_observation),
            objective_evaluations=calls[0],match_calls=match_calls[0],outer_iterations=outer_count,
            reason='LOCAL_REFINEMENT_ONLY_NO_ACCURACY_CLAIM')
    finally: ACTIVE_IMAGE.reset(token)
