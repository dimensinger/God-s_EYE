"""Build isolated C0 labels from training geometry and generator lineage."""
from __future__ import annotations

import json
from pathlib import Path
import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

from tools.pose_speedup_v03.phase00 import lines
from tools.pose_mixed_joint.geometry_adapter import geometry
from .phase00 import RUN, TRAIN, VALID
from .phase01 import common_axis_state, write

OUT=RUN/'phase04/C0'
MAX_POINTS=16
UNMATCHED=14
KINDS=(("vertex","corners_xy","visible_corners",0),
       ("center","centers_xy","visible_centers",8))


def sources():
    return [TRAIN,RUN/'phase03/B2/new3072',RUN/'phase03/B3/new12288']


def projected_model(scene):
    q,_=common_axis_state(scene)
    g=geometry()
    K=np.asarray(scene['K'],float)
    xyz=np.concatenate((g.get_dynamic_corners('z',scene['theta1_deg'],scene['theta2_deg']),
                        g.CENTERS_3D),axis=0)
    xy,_=cv2.projectPoints(np.asarray(xyz,float),q[:3],q[3:6],K,None)
    xy=xy.reshape(-1,2)
    mapping={}
    errors={}
    for kind,coord_key,mask_key,offset in KINDS:
        original=np.asarray(scene[coord_key],float)
        modeled=xy[offset:offset+(8 if kind=='vertex' else 6)]
        distance=np.linalg.norm(original[:,None,:]-modeled[None,:,:],axis=2)
        rows,cols=linear_sum_assignment(distance)
        if max(distance[rows,cols])>1e-5:
            raise RuntimeError(f'Canonical slot mismatch: {kind} {max(distance[rows,cols])}')
        full={int(r):int(c)+offset for r,c in zip(rows,cols)}
        mapping[kind]=[full[int(i)] for i in np.flatnonzero(scene[mask_key])]
        errors[kind]=float(max(distance[rows,cols]))
    return q,xy,mapping,errors


def features_and_labels(obs,truth,lineage):
    scene=truth['scene']
    q,model_xy,slot_map,errors=projected_model(scene)
    X,mask,used,truncated=encode_observation(obs)
    Y=np.full(MAX_POINTS,-100,np.int64)
    index=0
    for kind,_,_,_ in KINDS:
        info=lineage['kinds'][kind]
        points=obs['observed_rois'][0]['points'][kind]
        matched=info['matched']
        if len(points)!=len(matched)+len(info['extras']):
            raise RuntimeError('Generator lineage and observation length differ')
        for j in range(used[kind]):
            Y[index]=slot_map[kind][int(matched[j]['gt_index'])] if j<len(matched) else UNMATCHED
            index+=1
    box=np.asarray(obs['observed_rois'][0]['roi'],float)
    w,h=np.maximum(box[2:]-box[:2],1.)
    template=(model_xy-box[:2])/[w,h]
    return X,Y,mask,np.asarray(q[6:8],np.float32),np.asarray(template,np.float32),truncated,errors


def encode_observation(obs):
    roi=obs['observed_rois'][0]
    box=np.asarray(roi['roi'],float)
    w,h=np.maximum(box[2:]-box[:2],1.)
    image_w,image_h=obs['image_size']
    context=[float((box[0]+box[2])/(2*image_w)),float((box[1]+box[3])/(2*image_h)),
             float(np.log(w/image_w)),float(np.log(h/image_h))]
    K=np.asarray(obs['K'],float)
    X=np.zeros((MAX_POINTS,11),np.float32)
    mask=np.zeros(MAX_POINTS,bool)
    used={"vertex":0,"center":0}
    truncated=0
    for kind,_,_,_ in KINDS:
        points=roi['points'][kind]
        for j,point in enumerate(points):
            idx=sum(used.values())
            if idx>=MAX_POINTS:
                truncated+=len(points)-j
                break
            xy=np.asarray(point['xy_full'],float)
            norm=np.asarray(point['xy_roi_norm'],float)
            camera=np.asarray([(xy[0]-K[0,2])/K[0,0],(xy[1]-K[1,2])/K[1,1]])
            X[idx]=np.asarray([*norm,*camera,float(point.get('confidence') or 0.),
                               float(kind=='vertex'),float(kind=='center'),*context],np.float32)
            mask[idx]=True
            used[kind]+=1
    return X,mask,used,truncated


def load_rows(root):
    gt={row['frame_key']:row for row in lines(root/'hidden_gt.jsonl')}
    errors={row['frame_key']:row for row in lines(root/'error_lineage.jsonl')}
    observations=list(lines(root/'observations.jsonl'))
    if len(observations)!=len(gt) or len(gt)!=len(errors):
        raise RuntimeError('Data source row count mismatch')
    return [(row,gt[row['frame_key']],errors[row['frame_key']]) for row in observations]


def build(root_list,out):
    rows=[]; per_source=[]; identities=[]
    for root in root_list:
        group=load_rows(root)
        per_source.append(dict(path=str(root),rows=len(group)))
        rows.extend(group)
        identities.extend(f'{root.name}:{obs["frame_key"]}' for obs,_,_ in group)
    x=[];y=[];m=[];ang=[];uv=[];truncated=0;max_error=0.
    for obs,truth,lineage in rows:
        result=features_and_labels(obs,truth,lineage)
        a,b,c,d,e,n,errors=result
        x.append(a);y.append(b);m.append(c);ang.append(d);uv.append(e)
        truncated+=n
        max_error=max(max_error,*errors.values())
    out.parent.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(out,X=np.asarray(x),Y=np.asarray(y),mask=np.asarray(m),
                        angles=np.asarray(ang),template_uv=np.asarray(uv))
    return dict(rows=len(rows),sources=per_source,retained_points=int(sum(z.sum() for z in m)),
                truncated_points=truncated,matched_points=int(sum(((a>=0)&(a<14)).sum() for a in y)),
                unmatched_points=int(sum((a==UNMATCHED).sum() for a in y)),
                max_canonical_slot_projection_error_px=max_error,
                all_keys_unique=len(identities)==len(set(identities)))


def main():
    train=build(sources(),OUT/'train.npz')
    tune=build([RUN/'phase03/tune256'],OUT/'tune.npz')
    if train['rows']!=16384 or tune['rows']!=256 or not train['all_keys_unique'] or not tune['all_keys_unique']:
        raise RuntimeError('C0 data contract failed')
    write(OUT/'data_contract.json',dict(train=train,tune=tune,
        geometry_grouping='One observation per unique generated geometry; train/tune isolation inherited and checked in Phase 3',
        heldout192_read=False,validation_gt_read=False))

if __name__=='__main__':main()
