"""Projection check for every C1 joint cube-equivalent label mapping."""
import cv2
import numpy as np
from tools.pose_speedup_v03.phase00 import lines
from tools.pose_mixed_joint.geometry_adapter import axial_symmetries,geometry
from .phase00 import TRAIN,RUN
from .phase01 import common_axis_state,write
from .phase04_c1_data import equivalent_targets

OUT=RUN/'phase04/C1'


def point_cloud(angles):
    g=geometry()
    return np.concatenate((g.get_dynamic_corners('z',*np.degrees(angles)),g.CENTERS_3D),axis=0)


def main():
    selected=[]
    rows=list(lines(TRAIN/'hidden_gt.jsonl'))
    for axis in ('x','y','z',None):
        selected.append(next(row['scene'] for row in rows if row['scene']['axis']==axis))
    worst=0.;cases=[]
    for scene in selected:
        q,_=common_axis_state(scene)
        K=np.asarray(scene['K'],float)
        old=point_cloud(q[6:8])
        old_uv=cv2.projectPoints(old,q[:3],q[3:6],K,None)[0].reshape(-1,2)
        maps,angles,_,_=equivalent_targets(q,np.arange(14,dtype=int),old_uv)
        R=cv2.Rodrigues(q[:3])[0]
        for index,S in enumerate(axial_symmetries()):
            new_rotation=cv2.Rodrigues(R@S.T)[0].reshape(3)
            new_uv=cv2.projectPoints(point_cloud(angles[index]),new_rotation,q[3:6],K,None)[0].reshape(-1,2)
            error=float(np.max(np.linalg.norm(old_uv-new_uv[maps[index]],axis=1)))
            worst=max(worst,error)
            cases.append(dict(axis=scene['axis'] or 'static',symmetry=index,
                              z_flipped=bool(S[2,2]<0),max_reprojection_error_px=error))
    if worst>1e-6:raise RuntimeError(f'Joint symmetry projection mismatch: {worst}')
    write(OUT/'symmetry_projection_test.json',dict(cases=len(cases),max_error_px=worst,rows=cases))

if __name__=='__main__':main()
