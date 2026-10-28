"""Batch rotation dispatch for the frozen per-row compensated rescue lift.

No observation/result cache. Per-row scalar arithmetic, cameras and depth tests
remain original. Any unusual exception replays the original adapter, preserving
its row-order exception and count semantics. diagnostics=True stays scalar.
"""
import numpy as np
from scipy.spatial.transform import Rotation


def install(BatchFitFrame, frozen, adapter):
    original=BatchFitFrame.lift
    if not getattr(original,'_frozen_compensation_installed',False):
        raise RuntimeError('Frozen compensated lift must be installed first')
    def lift(frame,members,transforms,roi_margin=1.5,rounds=3):
        if (adapter.diagnostics or not adapter.enabled or roi_margin!=1.5 or rounds!=3
            or not isinstance(members,(list,tuple)) or not isinstance(transforms,(list,tuple))):
            return original(frame,members,transforms,roi_margin,rounds)
        if not len(members):return []
        # Do not increment counters until successful batch completion. Any
        # unexpected failure can replay the exact original sequential adapter.
        saved_counts=dict(frame.counts)
        missing_before=[]
        try:
            q0s=[];centers=[];desired=[];points=[];a=[]
            for member,H in zip(members,transforms):
                key=int(member)
                if key not in frame.member_cache.lifts and key not in missing_before:missing_before.append(key)
                q0_readonly,_=frame.member_cache.lift_geometry(member)
                if q0_readonly.dtype != np.dtype(np.float64) or q0_readonly.shape != (8,):
                    raise ValueError('Use original adapter for unusual q0 dtype/shape')
                q0=q0_readonly.copy();q0s.append(q0)
                centers.append(frozen.apply(np.array([[160.,160.]]),np.linalg.inv(H))[0])
                gain=np.sqrt(abs(np.linalg.det(H[:2,:2])))
                desired.append(320/(gain*1.5))
                a.append(q0[3:6]/np.linalg.norm(q0[3:6]))
                pts=frozen.VERTICES.copy()
                ang=np.where(frozen.LAYER>0,-q0[6],np.where(frozen.LAYER<0,q0[7],0))
                c,s=np.cos(ang),np.sin(ang);x,y=pts[:,:2].T.copy()
                pts[:,0]=c*x-s*y;pts[:,1]=s*x+c*y;points.append(pts)
            q0s=np.stack(q0s);q=q0s.copy()
            q0_rotations=Rotation.from_rotvec(q0s[:,:3]).as_matrix()
            active=list(range(len(q)));failed=set()
            for _ in range(3):
                if not active:break
                Cs=[np.eye(3) for i in active];changed=[];vectors=[]
                for j,i in enumerate(active):
                    b=q[i,3:6]/np.linalg.norm(q[i,3:6])
                    v=np.cross(a[i],b);c=np.clip(np.dot(a[i],b),-1,1);s=np.linalg.norm(v)
                    if not s<1e-15:changed.append(j);vectors.append(v/s*np.arctan2(s,c))
                if changed:
                    matrices=Rotation.from_rotvec(np.stack(vectors)).as_matrix()
                    for j,R in zip(changed,matrices):Cs[j]=R
                matrices=np.stack([C@q0_rotations[i] for C,i in zip(Cs,active)])
                q[active,:3]=Rotation.from_matrix(matrices).as_rotvec()
                rotations=Rotation.from_rotvec(q[active,:3]).as_matrix()
                survivors=[]
                for i,R in zip(active,rotations):
                    rotated=points[i]@R.T
                    try:
                        xy=frozen.project(rotated+q[i,3:6])
                    except ValueError as exc:
                        if str(exc)!='Nonpositive depth during physical lift':raise
                        failed.add(i);continue
                    lo,hi=xy.min(0),xy.max(0);mid=(lo+hi)/2;side=max(hi-lo)
                    q[i,3:6]*=side/desired[i]
                    q[i,3:5]+=(centers[i]-mid)*q[i,5]/np.array([1400.,1400.])
                    survivors.append(i)
                active=survivors
            for i in active:
                if not np.isfinite(q[i]).all():
                    raise RuntimeError('Nonfinite compensated rescue result: stop for compatibility review')
            result=[None if i in failed else q[i] for i in range(len(q))]
            frame.counts['lift_failures']+=len(failed)
            frame.counts['lifted_rows']+=len(result)-len(failed)
            return result
        except Exception:
            for m in missing_before:frame.member_cache.lifts.pop(m,None)
            frame.counts.clear();frame.counts.update(saved_counts)
            return original(frame,members,transforms,roi_margin,rounds)
    lift._frozen_compensation_installed=True
    lift._batched_rescue_compensation_installed=True
    BatchFitFrame.lift=lift
    return original
