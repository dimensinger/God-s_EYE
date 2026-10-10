"""Observation-only fixed-anchor groups; grouping alone drops no candidate."""
from functools import lru_cache
import cv2
import numpy as np
from core.metrics.facelet_geometry import build_facelet_geometry
from tools.pose_mixed_joint.geometry_adapter import geometry
from tools.pose_speedup_v01.surface_guard import SurfaceGuard
LIMITS=dict(layer_diameter_deg=10.,rotation_deg=2.,relative_depth=.02,node_pixels=5.)

@lru_cache(maxsize=1)
def middle_nodes():
    shell=build_facelet_geometry()
    ids=np.flatnonzero(np.abs(shell.centers_model[:,2])<=.5)
    nodes=np.unique(shell.corners_model[ids].reshape(-1,3),axis=0)
    if len(nodes)+8>64: raise ValueError('Grouping node budget exceeded')
    nodes.setflags(write=False)
    return nodes

def projection(q,K):
    corners=geometry().get_dynamic_corners('z',*np.degrees(q[6:]))
    nodes=np.vstack((corners,middle_nodes()))
    R=cv2.Rodrigues(q[:3])[0];depth=(nodes@R.T+q[3:6])[:,2]
    if not np.isfinite(depth).all() or np.any(depth<=0): return None
    return cv2.projectPoints(nodes,q[:3],q[3:6],K,None)[0].reshape(-1,2)

def correspondence(item):
    m=item.get('match')
    return None if m is None else (tuple(m.vertices.predicted_indices),tuple(m.centers.predicted_indices))

def group_candidates(items,K):
    if len(items)>32: raise ValueError('First experiment only groups up to 32 refinement starts')
    K=np.asarray(K,float)
    if K.shape!=(3,3) or not np.isfinite(K).all(): raise ValueError('Invalid camera')
    guard=SurfaceGuard();prepared=[];groups=[];reasons={};comparisons=0
    for index,item in enumerate(items):
        q=np.asarray(item['q'],float)
        valid=guard.valid(item,'grouping') and item.get('axis','z')=='z'
        R=cv2.Rodrigues(q[:3])[0] if valid else None
        prepared.append(dict(q=q,valid=valid,R=R,xy=None,match=correspondence(item)))
        def check(group):
            anchor=group['anchor'];left=prepared[anchor];right=prepared[index]
            if not left['valid'] or not right['valid']: return 'INVALID_SINGLETON'
            if items[anchor].get('_roi_index',0)!=item.get('_roi_index',0): return 'DIFFERENT_ROI'
            if left['match'] is None or left['match']!=right['match']: return 'DIFFERENT_CORRESPONDENCE'
            for member in group['members']:
                delta=np.degrees(q[6:]-prepared[member]['q'][6:])
                if np.any(np.abs(delta)>45.+1e-9): return 'UNVERIFIED_WRAP_MAPPING'
                distance=np.abs((delta+45.)%90.-45.)
                if np.any(distance>LIMITS['layer_diameter_deg']+1e-9): return 'ANGLE_DIAMETER'
            cosine=(np.trace(left['R'].T@R)-1.)/2.
            if np.degrees(np.arccos(np.clip(cosine,-1.,1.)))>LIMITS['rotation_deg']+1e-9:
                return 'ROTATION_DIFFERENCE'
            if left['q'][5]<=0 or q[5]<=0: return 'NONPOSITIVE_DEPTH'
            if abs(q[5]/left['q'][5]-1.)>LIMITS['relative_depth']+1e-12:
                return 'DEPTH_DIFFERENCE'
            if left['xy'] is None: left['xy']=projection(left['q'],K)
            if right['xy'] is None: right['xy']=projection(q,K)
            if left['xy'] is None or right['xy'] is None: return 'INVALID_NODE_DEPTH'
            if not np.isfinite(right['xy']).all() or not np.isfinite(left['xy']).all():
                return 'NONFINITE_NODE'
            if np.linalg.norm(left['xy']-right['xy'],axis=1).max()>LIMITS['node_pixels']+1e-9:
                return 'PROJECTED_SHAPE_DIFFERENCE'
            return None
        assigned=False
        for group in groups:
            comparisons+=1;reason=check(group)
            if reason is None:
                group['members'].append(index);assigned=True;break
            reasons[reason]=reasons.get(reason,0)+1
        if not assigned: groups.append(dict(anchor=index,members=[index]))
    first=sorted(set(range(min(4,len(items))))|{g['anchor'] for g in groups})
    return dict(groups=groups,priority_starts=first,original_starts=len(items),
        deferred_starts=[i for i in range(len(items)) if i not in first],
        pair_checks=comparisons,rejected_reasons=reasons,limits=dict(LIMITS),
        no_candidates_removed=True,representative_optimization_enabled=False,
        node_count=8+len(middle_nodes()),surface_checks=guard.report()['unique_surface_checks'])
