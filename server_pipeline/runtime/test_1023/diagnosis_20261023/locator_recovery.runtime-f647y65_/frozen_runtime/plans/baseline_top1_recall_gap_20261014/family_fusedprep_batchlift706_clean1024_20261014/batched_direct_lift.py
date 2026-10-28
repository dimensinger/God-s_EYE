"""Direct compensated lift: per-row arithmetic, batched SciPy conversions only."""
import numpy as np
from scipy.spatial.transform import Rotation

def install(retrieval_carry, frozen):
    original = retrieval_carry.lift_q_fast_batch
    def lift(seeds,H,roi_margin=1.5,rounds=3,q_initial=None):
        if roi_margin!=1.5 or rounds!=3:
            return original(seeds,H,roi_margin,rounds,q_initial=q_initial)
        q0s=np.stack([retrieval_carry.g.raw_to_internal(raw) for raw in seeds]) if q_initial is None else np.asarray(q_initial).copy()
        if not len(q0s):return original(seeds,H,roi_margin,rounds,q_initial=q_initial)
        try:
            q=q0s.copy()
            center=frozen.apply(np.array([[160.,160.]]),np.linalg.inv(H))[0]
            gain=np.sqrt(abs(np.linalg.det(H[:2,:2])))
            desired=320/(gain*1.5)
            q0_rotations=Rotation.from_rotvec(q0s[:,:3]).as_matrix()
            a=[row[3:6]/np.linalg.norm(row[3:6]) for row in q0s]
            points=[]
            for row in q0s:
                pts=frozen.VERTICES.copy()
                ang=np.where(frozen.LAYER>0,-row[6],np.where(frozen.LAYER<0,row[7],0))
                c,s=np.cos(ang),np.sin(ang)
                x,y=pts[:,:2].T.copy()
                pts[:,0]=c*x-s*y;pts[:,1]=s*x+c*y
                points.append(pts)
            for it in range(rounds):
                Cs=[np.eye(3) for row in q];active=[];vectors=[]
                for i,row in enumerate(q):
                    b=row[3:6]/np.linalg.norm(row[3:6])
                    v=np.cross(a[i],b);c=np.clip(np.dot(a[i],b),-1,1);s=np.linalg.norm(v)
                    if not s<1e-15:
                        active.append(i);vectors.append(v/s*np.arctan2(s,c))
                if active:
                    matrices=Rotation.from_rotvec(np.stack(vectors)).as_matrix()
                    for i,R in zip(active,matrices):Cs[i]=R
                matrices=np.stack([C@R for C,R in zip(Cs,q0_rotations)])
                q[:,:3]=Rotation.from_matrix(matrices).as_rotvec()
                rotations=Rotation.from_rotvec(q[:,:3]).as_matrix()
                for i,row in enumerate(q):
                    rotated=points[i]@rotations[i].T
                    xy=frozen.project(rotated+row[3:6]);lo,hi=xy.min(0),xy.max(0);mid=(lo+hi)/2;side=max(hi-lo)
                    row[3:6]*=side/desired
                    row[3:5]+=(center-mid)*row[5]/np.array([1400.,1400.])
            if not np.isfinite(q).all():
                return original(seeds,H,roi_margin,rounds,q_initial=q_initial)
        except (ValueError,np.linalg.LinAlgError):
            return original(seeds,H,roi_margin,rounds,q_initial=q_initial)
        return q,dict(method='frozen_minimal_view_ray_rotation_three_bbox_steps',rounds=rounds,projection_bbox_calls=rounds,
            assumptions='known centered square ROI with declared bbox margin; common camera axes and K; positive-depth solid rigid layers',seed_lift_validated=False,implementation_equivalence_validated=False)
    retrieval_carry.lift_q_fast_batch=lift
    return original
