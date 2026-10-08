"""Observation-only geometry helpers; no datasets, frame IDs or GT access."""
from functools import lru_cache
import itertools
import cv2
import numpy as np
from tools.a192_pose_iou_validation.d4_adapter import _modules
from tools.a192_pose_iou_validation.robust_d4_refine import project_state
SCALES=np.array([np.radians(1.)]*3+[.03]*3+[np.radians(1.)]*2)

def geometry(): return _modules()[2]
def periodic_angle(angle): return (np.asarray(angle)+np.pi/4)%(np.pi/2)-np.pi/4

def full_spectrum(J):
    J=np.asarray(J,float)
    if J.ndim!=2 or J.shape[1]!=8 or not np.isfinite(J).all(): raise ValueError('Expected finite m x 8 Jacobian')
    if not len(J): return np.zeros(8),np.eye(8),0
    _,s,vt=np.linalg.svd(J,full_matrices=True)
    rank=int(np.sum(s>max(1e-10,float(s[0])*1e-8)))
    return np.pad(s,(0,8-len(s))),vt,rank

@lru_cache(maxsize=1)
def axial_symmetries():
    rotations=[]
    for perm in itertools.permutations(range(3)):
        for signs in itertools.product((-1,1),repeat=3):
            S=np.eye(3)[:,perm]*np.array(signs)
            if np.linalg.det(S)>.5 and abs(S[2,2])>.5: rotations.append(S)
    assert len(rotations)==8
    return tuple(rotations)

@lru_cache(maxsize=3)
def correspondence_templates(kind):
    g=geometry();c=np.asarray(g.CENTERS_3D,float)
    v=np.asarray(g.get_dynamic_corners('z',0.,0.),float);maps=[]
    for S in axial_symmetries():
        cm=np.linalg.norm((c@S.T)[:,None]-c[None,:],axis=2).argmin(1)
        vm=np.linalg.norm((v@S.T)[:,None]-v[None,:],axis=2).argmin(1)
        maps.append((cm,vm))
    if kind=='C3':
        raw=[t for t in itertools.permutations(range(6),3)
             if all(abs(c[i]@c[j])<1e-9 for i,j in itertools.combinations(t,2))]
        mapped=lambda t,cm,vm:tuple(int(cm[i]) for i in t)
    elif kind=='C2V':
        raw=[(i,j,k) for i,j in itertools.permutations(range(6),2)
             if abs(c[i]@c[j])<1e-9 for k in range(8)]
        mapped=lambda t,cm,vm:(int(cm[t[0]]),int(cm[t[1]]),int(vm[t[2]]))
    elif kind=='C1V':
        raw=[(i,j,k) for i in range(6) for j,k in itertools.permutations(range(8),2)
             if v[j,2]*v[k,2]>0]
        mapped=lambda t,cm,vm:(int(cm[t[0]]),int(vm[t[1]]),int(vm[t[2]]))
    else: raise ValueError(kind)
    return tuple(sorted({min(mapped(t,cm,vm) for cm,vm in maps) for t in raw}))

def raw_jacobian(q,K,vertex_ids,center_ids,sigma=3.):
    def values(state):
        v,c=project_state(state,K,geometry())
        return np.vstack((v[np.asarray(vertex_ids,int)],c[np.asarray(center_ids,int)])).ravel()/sigma
    q=np.asarray(q,float);columns=[]
    for j in range(8):
        step=np.zeros(8);step[j]=SCALES[j]*1e-4
        columns.append((values(q+step)-values(q-step))/(2e-4))
    return np.column_stack(columns)

def eliminate_translation(X,R,image_points,K,weights=None):
    X=np.asarray(X,float).reshape(-1,3);u=np.asarray(image_points,float).reshape(-1,2)
    R=np.asarray(R,float);K=np.asarray(K,float)
    if len(X)!=len(u) or not all(np.isfinite(a).all() for a in (X,u,R,K)):
        raise ValueError('Invalid bearing least-squares inputs')
    if not len(X): return None,dict(rank=0,reason='EMPTY')
    w=np.ones(len(X)) if weights is None else np.asarray(weights,float)
    if w.shape!=(len(X),) or (w<0).any() or not np.isfinite(w).all(): raise ValueError('Invalid weights')
    d=np.linalg.solve(K,np.c_[u,np.ones(len(u))].T).T
    d/=np.linalg.norm(d,axis=1)[:,None]
    P=np.eye(3)[None]-d[:,:,None]*d[:,None,:]
    A=np.einsum('n,nij->ij',w,P);b=np.einsum('n,nij,nj->i',w,P,X@R.T)
    singular=np.linalg.svd(A,compute_uv=False)
    rank=int(np.sum(singular>max(float(singular[0])*1e-9,1e-12)))
    if rank<3: return None,dict(rank=rank,reason='UNDETERMINED_TRANSLATION')
    t=np.linalg.lstsq(A,-b,rcond=1e-10)[0]
    return t,dict(rank=rank,condition=float(singular[0]/singular[-1]),reason='PROPOSAL_ONLY')

def plane_angle_proposals(R,t,K,vertices,exclude=()):
    vertices=np.asarray(vertices,float).reshape(-1,2);result={1:[],-1:[]}
    if not len(vertices): return result
    base=np.asarray(geometry().get_dynamic_corners('z',0.,0.))
    half=float(np.abs(base[:,2]).max());radius=np.sqrt(2.)*half
    rays=np.linalg.solve(np.asarray(K),np.c_[vertices,np.ones(len(vertices))].T).T@R
    tb=np.asarray(t)@R
    for side in (1,-1):
        for i,d in enumerate(rays):
            if i in exclude or abs(d[2])<1e-10: continue
            depth=(side*half+tb[2])/d[2]
            if depth<=1e-6: continue
            p=depth*d-tb
            phase=np.arctan2(p[1],p[0])-np.pi/4
            angle=periodic_angle(-phase if side==1 else phase)
            result[side].append(dict(angle_rad=float(angle),observation_index=i,
                radial_error=float(abs(np.linalg.norm(p[:2])-radius))))
        result[side].sort(key=lambda x:(x['radial_error'],x['observation_index']))
    return result
