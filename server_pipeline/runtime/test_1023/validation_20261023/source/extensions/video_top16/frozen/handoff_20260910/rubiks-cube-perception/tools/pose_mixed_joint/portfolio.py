"""Bounded, observation-only ranking and weak-direction proposals."""
import cv2
import numpy as np
from .candidate_helpers import state,serialize,middle_shift
from .geometry_adapter import geometry,raw_jacobian,full_spectrum,SCALES
from tools.a192_pose_iou_validation.candidate_cover import facelet_descriptor,boundary_sample_distance,polygon_match_distance
from tools.a192_pose_iou_validation.candidate_visibility import ACTIVE_IMAGE,visibility_masks
from tools.a192_pose_iou_validation.robust_d4_refine import project_state,match_state
from tools.a192_pose_iou_validation.robust_d4_matching import match_anonymous
from tools.a192_pose_iou_validation.periodic_angles import canonicalize_q_angles
from tools.top64_uniform_error.solver import _item,_legal

def unique(candidates):
    seen=set();out=[]
    for c in candidates:
        if c['candidate_id'] in seen: continue
        out.append(c);seen.add(c['candidate_id'])
    return out

def legacy_key(c): return (-c['observation_support'],c['point_cost'])

def robust_rank(candidates,record,tau):
    assert tau in (5.,8.,12.);K=np.asarray(record['K'],float);g=geometry();ranked=[]
    token=ACTIVE_IMAGE.set(tuple(record['image_size']))
    try:
        for i,candidate in enumerate(unique(candidates)[:32]):
            q=state(candidate);pv,pc=project_state(q,K,g);vv,cc=visibility_masks(q,K,g)
            m=match_anonymous(record['vertices_xy'],record['centers_xy'],pv,pc,3.,3.,
                dummy_z=(tau-3.)/3.,saturation_radius_px=3.,vertex_visible=vv,center_visible=cc)
            matched=sum(j is not None and d<=5. for cm in (m.vertices,m.centers)
                        for j,d in zip(cm.predicted_indices,cm.distances_px))
            ranked.append({**candidate,'robust_cost':float(m.cost_per_observation),
                           'robust_support':matched,'input_order':i})
    finally: ACTIVE_IMAGE.reset(token)
    ranked.sort(key=lambda c:(c['robust_cost'],-c['robust_support'],c['input_order']))
    return [{**c,'rank':i+1} for i,c in enumerate(ranked[:16])],len(ranked)

def spread(candidates,K,protected=()):
    ordered=sorted(unique(candidates),key=legacy_key)
    if not ordered: return []
    cache={}
    def desc(c):
        key=c['candidate_id']
        if key not in cache: cache[key]=facelet_descriptor(state(c),K)
        return cache[key]
    def distance(a,b): return boundary_sample_distance(desc(a),desc(b))
    def duplicate(a,b):
        return distance(a,b)<=.25 and polygon_match_distance(desc(a),desc(b))<=.25
    selected=[]
    for c in list(protected)[:4]:
        if all(not duplicate(c,d) for d in selected): selected.append(c)
    for c in ordered:
        if len(selected)>=4: break
        if all(not duplicate(c,d) for d in selected): selected.append(c)
    representatives=list(selected);threshold=max(c['observation_support'] for c in ordered)-1
    for c in ordered:
        if len(representatives)>=32: break
        if c['observation_support']>=threshold and all(distance(c,d)>3. for d in representatives): representatives.append(c)
    remaining=[c for c in representatives if c['candidate_id'] not in {d['candidate_id'] for d in selected}]
    while len(selected)<16 and remaining:
        pick=max(range(len(remaining)),key=lambda i:min(distance(remaining[i],d) for d in selected))
        selected.append(remaining.pop(pick))
    for c in ordered:
        if len(selected)>=16: break
        if all(not duplicate(c,d) for d in selected): selected.append(c)
    return [{**c,'rank':i+1} for i,c in enumerate(selected)]

def weak_proposals(candidates,record,budget=24):
    assert 0<=budget<=24
    K=np.asarray(record['K'],float);g=geometry();v=np.asarray(record['vertices_xy'],float).reshape(-1,2)
    c=np.asarray(record['centers_xy'],float).reshape(-1,2);parents=[];out=[];checks=0
    for candidate in candidates:
        if candidate['source']=='global_prior' or candidate['observation_support']<3: continue
        q=state(candidate);pv,pc=project_state(q,K,g)
        vec=pv[np.lexsort((pv[:,1],pv[:,0]))].ravel()
        if all(np.max(np.abs(vec-old[1]))>3. for old in parents): parents.append((candidate,vec))
        if len(parents)==4: break
    token=ACTIVE_IMAGE.set(tuple(record['image_size']))
    try:
        for parent,_ in parents:
            if checks>=budget: break
            q=state(parent);checks+=1
            m=match_state(q,v,c,K,g,3.,3.,saturation_radius_px=3.,correct_radius_px=5.)
            vids=[j for j,ok in zip(m.vertices.predicted_indices,m.vertices.correct_flags) if j is not None and ok]
            cids=[j for j,ok in zip(m.centers.predicted_indices,m.centers.correct_flags) if j is not None and ok]
            side=any(np.linalg.norm(np.asarray(g.CENTERS_3D)[j,:2])>1e-9 for j in cids)
            proposals=[]
            if not side:
                proposals=[('middle',d,middle_shift(q,d)) for d in (-30.,30.,-15.,15.,-45.)]
            else:
                _,vt,_=full_spectrum(raw_jacobian(q,K,vids,cids));pv,pc=project_state(q,K,g)
                for di,direction in enumerate(vt[-2:]):
                    dq=direction*SCALES;a,b=project_state(q+dq,K,g)
                    dis=np.r_[np.linalg.norm(a[vids]-pv[vids],axis=1),np.linalg.norm(b[cids]-pc[cids],axis=1)]
                    sensitivity=max(float(dis.max()) if len(dis) else 0.,1e-9)
                    for target in (1.5,3.):
                        for sign in (-1,1):
                            p=canonicalize_q_angles(q+sign*min(target/sensitivity,5.)*dq)
                            proposals.append(('weak', (di,target,sign),p))
            for name,value,p in proposals:
                if checks>=budget: break
                checks+=1
                if not _legal(dict(q=p),g): continue
                try: item=_item(p,v,c,K,g,'uncertainty_'+name,(parent['candidate_id'],value))
                except (ValueError,cv2.error,np.linalg.LinAlgError): continue
                out.append(serialize(item))
    finally: ACTIVE_IMAGE.reset(token)
    return out,dict(full_checks=checks,parents=len(parents),proposals=len(out))
