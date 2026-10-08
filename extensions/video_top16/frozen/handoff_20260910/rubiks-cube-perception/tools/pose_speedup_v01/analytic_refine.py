"""S2 experiment: give the unchanged D4 optimizer an analytic Jacobian."""
from contextlib import contextmanager
from types import FunctionType
import numpy as np
from scipy.optimize._numdiff import approx_derivative
from tools.a192_pose_iou_validation import robust_d4_refine as original
from tools.a192_pose_iou_validation.candidate_visibility import visibility_masks
from tools.pose_mixed_joint.mixed_refine import project_with_jacobian, plateau_vector_jacobian
from tools.top64_uniform_error import solver

class UnsupportedDerivative(ValueError):
    pass

def fixed_jacobian(q,vertices,centers,K,geometry,match,vs,cs,delta,deadzone,saturation):
    K=np.asarray(K,float)
    if not (np.all(np.asarray(vs)==3.) and np.all(np.asarray(cs)==3.) and
            delta==2. and deadzone==0. and saturation==3.):
        raise UnsupportedDerivative('Residual configuration uses numerical derivative')
    if abs(K[0,1])+abs(K[1,0])+np.linalg.norm(K[2]-[0.,0.,1.])>1e-10:
        raise UnsupportedDerivative('Unsupported camera matrix')
    try:
        xy,jac=project_with_jacobian(q,K)
    except ValueError as error:
        if str(error)=='NONPOSITIVE_DEPTH':
            raise UnsupportedDerivative(str(error)) from error
        raise
    vv,cc=visibility_masks(q,K,geometry)
    rows=[]
    for points,cm,offset,visible in ((vertices,match.vertices,0,vv),(centers,match.centers,8,cc)):
        for point,index in zip(points,cm.predicted_indices):
            if index is None: continue
            if not visible[index]:
                rows.extend(np.zeros((2,8)));continue
            _,D=plateau_vector_jacobian(xy[index+offset]-point)
            rows.extend(D@jac[index+offset])
    result=np.asarray(rows,float).reshape(-1,8)
    if not np.isfinite(result).all(): raise UnsupportedDerivative('Nonfinite derivative')
    return result

def analytic_least_squares(fun,x0,*positional,**kwargs):
    if fun is not original._fixed_residual:
        return original.least_squares(fun,x0,*positional,**kwargs)
    bounds=kwargs.get('bounds',(-np.inf,np.inf))
    def jac(q,*args):
        try: return fixed_jacobian(q,*args)
        except UnsupportedDerivative:
            return approx_derivative(fun,q,method='2-point',args=args,bounds=bounds)
    return original.least_squares(fun,x0,*positional,**{**kwargs,'jac':jac})

@contextmanager
def enabled():
    namespace=dict(original.refine_state.__globals__)
    namespace['least_squares']=analytic_least_squares
    implementation=FunctionType(original.refine_state.__code__,namespace,
        'analytic_d4_refine',original.refine_state.__defaults__)
    implementation.__kwdefaults__=dict(original.refine_state.__kwdefaults__ or {})
    previous=solver.refine_state
    solver.refine_state=implementation
    try: yield
    finally: solver.refine_state=previous
