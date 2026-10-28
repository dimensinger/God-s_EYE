"""Isolated exact-scalar compensated lift: remove only discarded work.

No input/result cache. Three compensated rounds, same scipy conversions and
same floating operation order for every retained value. diagnostics=False only.
"""
import numpy as np
from scipy.spatial.transform import Rotation

def install(frozen):
    original=frozen.lift
    def lift(q0,H,rounds=3,align_ray=False):
        if not align_ray:
            return original(q0,H,rounds=rounds,align_ray=align_ray)
        q=q0.copy()
        center=frozen.apply(np.array([[160.,160.]]),np.linalg.inv(H))[0]
        gain=np.sqrt(abs(np.linalg.det(H[:2,:2])))
        desired=320/(gain*1.5)
        # These expressions had identical immutable inputs in each round.
        q0_rotation=Rotation.from_rotvec(q0[:3]).as_matrix()
        a=q0[3:6]/np.linalg.norm(q0[3:6])
        for it in range(rounds):
            b=q[3:6]/np.linalg.norm(q[3:6])
            v=np.cross(a,b);c=np.clip(np.dot(a,b),-1,1);s=np.linalg.norm(v)
            C=np.eye(3) if s<1e-15 else Rotation.from_rotvec(v/s*np.arctan2(s,c)).as_matrix()
            q[:3]=Rotation.from_matrix(C@q0_rotation).as_rotvec()
            rotated=frozen.verts(q)
            xy=frozen.project(rotated+q[3:6]);lo,hi=xy.min(0),xy.max(0);mid=(lo+hi)/2;side=max(hi-lo)
            q[3:6]*=side/desired
            q[3:5]+=(center-mid)*q[5]/np.array([1400.,1400.])
        return q,[]
    frozen.lift=lift
    return original
