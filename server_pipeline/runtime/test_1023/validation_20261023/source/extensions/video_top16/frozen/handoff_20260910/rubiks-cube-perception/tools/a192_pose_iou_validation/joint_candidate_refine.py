"""Current anonymous observations plus optional box/motion refinement.

Proposal only: no GT, no auto-acceptance, no calibrated posterior claim. Full
single-frame support and prior-supported partial evidence are reported apart.
"""
import cv2
from dataclasses import replace
import numpy as np
from scipy.optimize import least_squares
from core.utils import cube_model as geometry
from .robust_d4_matching import match_anonymous, robust_vector_residual
from .robust_d4_refine import project_state, _scaled_matching_jacobian
from .bbox_constraint import bbox_evidence, canonical_xyxy


def rotation_difference(left, right):
    return cv2.Rodrigues(cv2.Rodrigues(left)[0] @ cv2.Rodrigues(right)[0].T)[0].ravel()


def refine_observation(q0, observation, *, prior_q=None, motion_weight=0.,
                       bbox_weight=0., max_outer=3, max_nfev=35):
    vertices = np.asarray(observation['vertices_xy'],dtype=float).reshape(-1,2)
    centers = np.asarray(observation['centers_xy'],dtype=float).reshape(-1,2)
    K = np.asarray(observation['K'],dtype=float)
    q = np.asarray(q0,dtype=float).reshape(8).copy()
    box = observation.get('detector_bbox_xyxy')
    box_error = None
    if box is not None:
        try:
            canonical_xyxy(box,box_format='xyxy')
        except ValueError as error:
            box_error,box = str(error),None
    lower = np.array([-4*np.pi]*3+[-100.,-100.,.05]+[-np.pi/4]*2)
    upper = np.array([4*np.pi]*3+[100.,100.,100.]+[np.pi/4]*2)
    if np.any(q < lower) or np.any(q > upper):
        return {'status':'REQUIRES_STATE_TRANSITION','q':q.tolist(),'nfev':0}

    def associate(state):
        pv,pc = project_state(state,K,geometry)
        return match_anonymous(vertices,centers,pv,pc,3.,3.,
                               saturation_radius_px=3.,correct_radius_px=5.)

    def key(m):
        return (-(m.vertices.correct_count+m.centers.correct_count),m.cost_per_observation)

    match = associate(q)
    nfev = 0
    if len(vertices)+len(centers) == 0:
        return {'status':'NO_CURRENT_POINTS','q':q.tolist(),'nfev':0}
    for _ in range(max_outer):
        fixed = match
        def residual(state):
            pv,pc = project_state(state,K,geometry)
            values = []
            for observed,predicted,assignment in ((vertices,pv,fixed.vertices),(centers,pc,fixed.centers)):
                for point,index in zip(observed,assignment.predicted_indices):
                    if index is not None:
                        values.extend(robust_vector_residual(predicted[index]-point,3.,saturation_radius_px=3.))
            if box is not None and bbox_weight > 0:
                try:
                    cost = bbox_evidence(state,K,box,box_format='xyxy').cost
                except ValueError:
                    cost = 25.
                values.append(np.sqrt(2*bbox_weight*cost))
            if prior_q is not None and motion_weight > 0:
                delta = np.concatenate((rotation_difference(state[:3],prior_q[:3])/.15,
                    (state[3:6]-prior_q[3:6])/.3,
                    ((state[6:]-prior_q[6:]+np.pi/4)%(np.pi/2)-np.pi/4)/.2))
                values.extend(np.sqrt(motion_weight)*delta)
            # Constant unmatched cost does not affect a fixed-assignment step.
            return np.asarray(values) if values else np.zeros(1)
        fitted = least_squares(residual,q,bounds=(lower,upper),max_nfev=max_nfev,x_scale='jac')
        nfev += fitted.nfev
        proposed_match = associate(fitted.x)
        # Point support is primary. Preserve q0 outside this refiner as well.
        if key(proposed_match)[0] > key(match)[0]:
            break
        delta = np.linalg.norm(fitted.x-q)
        q,match = fitted.x,proposed_match
        if delta < 1e-7:
            break
    # Observability is evaluated only on supported matches, never on an
    # arbitrarily distant outlier that happens to receive a real assignment.
    def supported_only(m):
        return replace(m,predicted_indices=tuple(index if correct else None
            for index,correct in zip(m.predicted_indices,m.correct_flags)))
    supported = replace(match,vertices=supported_only(match.vertices),
                         centers=supported_only(match.centers))
    jac = _scaled_matching_jacobian(q,vertices,centers,K,geometry,supported,3.,3.)
    singular = np.linalg.svd(jac,compute_uv=False) if jac.size else np.array([])
    rank = int(np.sum(singular > singular[0]*1e-8)) if len(singular) else 0
    return {'status':'CURRENT_SUPPORTED' if rank==8 and match.vertices.correct_count>=4 and
                match.centers.correct_count>=1 else 'PRIOR_SUPPORTED_PARTIAL',
            'q':q.tolist(),'nfev':int(nfev),'data_rank':rank,
            'vertex_correct_count':match.vertices.correct_count,
            'center_correct_count':match.centers.correct_count,
            'point_cost':match.cost_per_observation,'bbox_error':box_error}
