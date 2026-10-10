"""Eight whole-sample equivalent labels; only the C1 training loss changes."""
from __future__ import annotations

import numpy as np
from scipy.optimize import linear_sum_assignment

from tools.pose_mixed_joint.geometry_adapter import axial_symmetries,geometry
from .phase00 import RUN
from .phase01 import write
from .phase04_data import sources,load_rows,features_and_labels,OUT as C0,UNMATCHED

OUT=RUN/'phase04/C1'


def equivalent_targets(q,y,uv):
    g=geometry()
    angle=np.asarray(q[6:8],float)
    old=np.concatenate((g.get_dynamic_corners('z',*np.degrees(angle)),g.CENTERS_3D),axis=0)
    target_y=[];target_angle=[];target_uv=[];max_error=0.
    for S in axial_symmetries():
        transformed_angle=angle[::-1].copy() if S[2,2]<0 else angle.copy()
        new=np.concatenate((g.get_dynamic_corners('z',*np.degrees(transformed_angle)),g.CENTERS_3D),axis=0)
        old_to_new=np.empty(14,int)
        for begin,end in ((0,8),(8,14)):
            distance=np.linalg.norm((old[begin:end]@S.T)[:,None,:]-new[None,begin:end,:],axis=2)
            rows,cols=linear_sum_assignment(distance)
            max_error=max(max_error,float(distance[rows,cols].max()))
            old_to_new[begin+rows]=begin+cols
        mapped=y.copy()
        valid=(mapped>=0)&(mapped<UNMATCHED)
        mapped[valid]=old_to_new[mapped[valid]]
        remapped_uv=np.empty_like(uv)
        remapped_uv[old_to_new]=uv
        target_y.append(mapped);target_angle.append(transformed_angle);target_uv.append(remapped_uv)
    if max_error>1e-8:raise RuntimeError(f'Whole-sample symmetry projection mismatch: {max_error}')
    return np.asarray(target_y),np.asarray(target_angle),np.asarray(target_uv),max_error


def build(root_list,out):
    data=[];max_error=0.;sources_report=[]
    for root in root_list:
        rows=load_rows(root)
        data.extend(rows)
        sources_report.append(dict(path=str(root),rows=len(rows)))
    X=[];Y=[];M=[];A=[];UV=[]
    for obs,truth,lineage in data:
        x,y,m,a,uv,_,_=features_and_labels(obs,truth,lineage)
        yy,aa,uu,error=equivalent_targets(np.r_[np.zeros(6),a],y,uv)
        X.append(x);Y.append(yy);M.append(m);A.append(aa);UV.append(uu)
        max_error=max(max_error,error)
    out.parent.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(out,X=np.asarray(X),Y=np.asarray(Y),mask=np.asarray(M),
                        angles=np.asarray(A,np.float32),template_uv=np.asarray(UV,np.float32))
    return dict(rows=len(data),sources=sources_report,whole_sample_symmetries=8,
                maximum_3d_mapping_error=max_error)


def main():
    train=build(sources(),OUT/'train.npz')
    tune=build([RUN/'phase03/tune256'],OUT/'tune.npz')
    if train['rows']!=16384 or tune['rows']!=256:raise RuntimeError('C1 row contract failed')
    with np.load(C0/'train.npz') as a,np.load(OUT/'train.npz') as b:
        if not np.array_equal(a['X'],b['X']) or not np.array_equal(a['mask'],b['mask']):
            raise RuntimeError('C1 changed training observations')
    write(OUT/'data_contract.json',dict(train=train,tune=tune,
          change='Whole-sample symmetry label set only; observations and grouping unchanged',
          validation_gt_read=False,heldout192_read=False))

if __name__=='__main__':main()
