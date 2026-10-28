"""Consistent partial matching and pose adjustment; no data or GT access."""
from dataclasses import replace
import cv2
import numpy as np
from scipy.optimize import least_squares
from .geometry_adapter import geometry,SCALES
from .mixed_refine import project_with_jacobian,plateau_vector_jacobian
from .candidate_helpers import state,serialize
from .plateau_retention import fully_saturated
from tools.a192_pose_iou_validation.robust_d4_matching import match_anonymous,huber_norm
from tools.a192_pose_iou_validation.robust_d4_refine import project_state
from tools.a192_pose_iou_validation.candidate_visibility import ACTIVE_IMAGE,visibility_masks
from tools.a192_pose_iou_validation.periodic_angles import canonicalize_q_angles
from tools.top64_uniform_error.solver import _item,_legal

def partial_match(q,record,tau):
    if tau not in (5.,8.,12.): raise ValueError('Only the three frozen outlier penalties are allowed')
    K=np.asarray(record['K'],float);g=geometry();v,c=project_state(q,K,g)
    vv,cc=visibility_masks(q,K,g)
    m=match_anonymous(record['vertices_xy'],record['centers_xy'],v,c,3.,3.,
        dummy_z=(tau-3.)/3.,saturation_radius_px=3.,vertex_visible=vv,center_visible=cc)
    def flags(cm):
        ok=tuple(j is not None and d<=5. for j,d in zip(cm.predicted_indices,cm.distances_px))
        return replace(cm,correct_flags=ok,correct_count=sum(ok))
    return replace(m,vertices=flags(m.vertices),centers=flags(m.centers))

def support(match): return match.vertices.correct_count+match.centers.correct_count

def adjust_once(parent,record,tau,initial,max_nfev=5):
    if max_nfev!=5: raise ValueError('This comparison fixes five objective evaluations')
    q=state(parent);K=np.asarray(record['K'],float);g=geometry();ids=[];points=[]
    for name,cm,offset in (('vertices_xy',initial.vertices,0),('centers_xy',initial.centers,8)):
        for point,index in zip(record[name],cm.predicted_indices):
            if index is not None: ids.append(index+offset);points.append(point)
    if len(ids)<3: return None,dict(full_checks=0,objective_evaluations=0,reason='LOW_MATCH_COUNT')
    ids=np.asarray(ids,int);target=np.asarray(points,float);cache={};calls=0
    dummy=float(huber_norm((tau-3.)/3.));hidden_value=np.sqrt(2.*dummy)
    def evaluate(value):
        nonlocal calls
        key=np.asarray(value).tobytes()
        if key in cache: return cache[key]
        calls+=1
        try:
            xy,J=project_with_jacobian(value,K);vv,cc=visibility_masks(value,K,g)
            visible=np.r_[vv,cc];residual=[];jacobian=[]
            for index,point in zip(ids,target):
                if not visible[index]:
                    residual.extend((hidden_value,0.));jacobian.extend(np.zeros((2,8)));continue
                r,D=plateau_vector_jacobian(xy[index]-point)
                residual.extend(r);jacobian.extend(D@J[index])
            answer=np.asarray(residual),np.asarray(jacobian)
        except (ValueError,FloatingPointError):
            answer=np.full(2*len(ids),1e3),np.zeros((2*len(ids),8))
        cache[key]=answer
        return answer
    lower=np.array([-4*np.pi]*3+[-100.,-100.,.05]+[-np.inf]*2)
    upper=np.array([4*np.pi]*3+[100.,100.,100.]+[np.inf]*2)
    if np.any(q<=lower) or np.any(q>=upper):
        return None,dict(full_checks=0,objective_evaluations=0,reason='OUTSIDE_LOCAL_BOUNDS')
    # Keep the local step within the already-used five scaled parameter units.
    lower=np.maximum(lower,q-5.*SCALES);upper=np.minimum(upper,q+5.*SCALES)
    result=least_squares(lambda x:evaluate(x)[0],q,jac=lambda x:evaluate(x)[1],
        bounds=(lower,upper),x_scale=SCALES,max_nfev=max_nfev,
        ftol=1e-8,xtol=1e-8,gtol=1e-8)
    proposed=canonicalize_q_angles(result.x)
    work=dict(full_checks=calls,objective_evaluations=calls,reason='NO_IMPROVEMENT')
    assert calls<=max_nfev
    if not _legal(dict(q=proposed),g): return None,work
    updated=partial_match(proposed,record,tau);work['full_checks']+=1
    if updated.cost_per_observation>=initial.cost_per_observation-1e-10:
        return None,work
    if updated.vertices.matched_count+updated.centers.matched_count<3:
        work['reason']='INSUFFICIENT_MATCHED_EVIDENCE';return None,work
    work['full_checks']+=1
    item=_item(proposed,np.asarray(record['vertices_xy']).reshape(-1,2),
        np.asarray(record['centers_xy']).reshape(-1,2),K,g,
        'consistent_robust_refined',(parent['candidate_id'],tau))
    child=serialize(item)
    child.update(robust_cost=float(updated.cost_per_observation),robust_support=support(updated),
        robust_tau=tau,parent_id=parent['candidate_id'])
    work.update(reason='ACCEPTED',cost_before=float(initial.cost_per_observation),
        cost_after=float(updated.cost_per_observation))
    return child,work

def predict(candidates,record,tau,budget=32):
    if not 0<=budget<=32: raise ValueError('Whole-frame robust work allowance exceeded')
    candidates=list(candidates)[:16]
    if fully_saturated(candidates) or not candidates:
        return dict(candidates=candidates,work=dict(full_checks=0,refinements=0),
            reason='SATURATED_OR_EMPTY_NO_NEW_EVIDENCE')
    if len(candidates)>budget:
        return dict(candidates=candidates,work=dict(full_checks=0,refinements=0),reason='NO_BUDGET')
    token=ACTIVE_IMAGE.set(tuple(record['image_size']));ranked=[];checks=0;refinements=[]
    try:
        for i,candidate in enumerate(candidates):
            matched=partial_match(state(candidate),record,tau);checks+=1
            ranked.append(dict(candidate={**candidate,'robust_cost':float(matched.cost_per_observation),
                'robust_support':support(matched),'robust_tau':tau,'input_order':i},match=matched))
        ranked.sort(key=lambda r:(r['candidate']['robust_cost'],-r['candidate']['robust_support'],
            r['candidate']['input_order']))
        children=[]
        for row in ranked[:2]:
            if checks+7>budget: break
            child,work=adjust_once(row['candidate'],record,tau,row['match'])
            checks+=work['full_checks'];refinements.append(work)
            if child is not None:
                child['input_order']=len(ranked)+len(children);children.append(child)
        all_candidates=[r['candidate'] for r in ranked]+children
        all_candidates.sort(key=lambda c:(c['robust_cost'],-c['robust_support'],c['input_order']))
        chosen=[];seen=set()
        for candidate in all_candidates:
            if candidate['candidate_id'] in seen: continue
            chosen.append({**candidate,'rank':len(chosen)+1});seen.add(candidate['candidate_id'])
            if len(chosen)==16: break
        assert checks<=budget
        return dict(candidates=chosen,work=dict(full_checks=checks,refinements=len(refinements),
            details=refinements,accepted_children=len(children)),reason='EXPERIMENTAL')
    finally: ACTIVE_IMAGE.reset(token)
