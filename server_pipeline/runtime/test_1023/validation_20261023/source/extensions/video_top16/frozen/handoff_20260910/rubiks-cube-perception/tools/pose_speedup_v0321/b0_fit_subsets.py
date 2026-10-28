"""Re-evaluate saved tiny weights; no further training."""
import json
import cv2
import numpy as np
import torch
from tools.pose_speedup_v031.phase04_data import sources
from tools.pose_speedup_v031.phase04_c1_train import tensors,losses
from tools.pose_speedup_v031.phase01 import common_axis_state
from tools.pose_mixed_joint.geometry_adapter import axial_symmetries,geometry
from .b0_learning import network,clean_inputs,WEIGHTS
from .common import OLD,RUN,read,write

def main():
    torch.set_num_threads(1);cv2.setNumThreads(1)
    selection=read(RUN/'B0/tiny_selection.json');indices=selection['indices'];wanted=set(indices)
    truths={};offset=0
    for root in sources():
        with (root/'hidden_gt.jsonl').open(encoding='utf-8') as stream:
            for line in stream:
                if offset in wanted:truths[offset]=json.loads(line)
                offset+=1
    all_data=tensors(OLD/'phase04/C1/train.npz');batch=tuple(t[indices] for t in all_data)
    constraints=read(RUN/'B0/tiny_observation_constraints.json')['frames'];rank={r['frame_index']:r['independent_angle_rank'] for r in constraints}
    report={}
    for arm,b in (('noisy',batch),('clean',clean_inputs(batch,indices))):
        report[arm]={}
        for checkpoint in ('initial','final'):
            net=network()
            if checkpoint=='final':net.load_state_dict(torch.load(RUN/'B0/tiny_fit'/arm/'diagnostic_only.pt',map_location='cpu',weights_only=True))
            with torch.no_grad():
                _,groups,syms=losses(net,b,WEIGHTS);_,raw=net(b[0],b[2])
                angle=torch.atan2(raw[...,0],raw[...,1])/4
            points=[]
            for k,i in enumerate(indices):
                group=int(groups[k]);s=int(syms[k]);pred=angle[k,group].numpy();target=b[3][k,s].numpy()
                q,_=common_axis_state(truths[i]['scene']);S=axial_symmetries()[s]
                R=cv2.Rodrigues(q[:3])[0]@S.T
                xyz=np.vstack((geometry().get_dynamic_corners('z',*np.degrees(pred)),geometry().CENTERS_3D))
                uv=cv2.projectPoints(xyz,cv2.Rodrigues(R)[0],q[3:6],np.asarray(truths[i]['scene']['K']),None)[0].reshape(-1,2)
                # Compare conditional projection to clean observed points in the same symmetry.
                clean_xyz=np.vstack((geometry().get_dynamic_corners('z',*np.degrees(target)),geometry().CENTERS_3D))
                clean_uv=cv2.projectPoints(clean_xyz,cv2.Rodrigues(R)[0],q[3:6],np.asarray(truths[i]['scene']['K']),None)[0].reshape(-1,2)
                labels=b[1][k,s].numpy();valid=(labels>=0)&(labels<14)&b[2][k].numpy()
                slots=labels[valid]
                err=np.abs((pred-target+np.pi/4)%(np.pi/2)-np.pi/4)*180/np.pi
                points.append(dict(training_index=i,local_angle_rank=rank[i],boundary=bool(max(abs(np.degrees(target)))>=40),
                    joint_error_deg=float(err.max()),relative_twist_error_deg=float(abs((sum(pred)-sum(target)+np.pi/4)%(np.pi/2)-np.pi/4)*180/np.pi),
                    conditional_clean_projection_rms_px=float(np.sqrt(np.mean(np.sum((uv[slots]-clean_uv[slots])**2,axis=1)))) if len(slots) else None))
            subsets={}
            for name,filtered in (('sufficient',[r for r in points if r['local_angle_rank']==2]),
                                  ('weak',[r for r in points if r['local_angle_rank']<2]),
                                  ('boundary',[r for r in points if r['boundary']])):
                subsets[name]=dict(count=len(filtered),
                    joint_error_median_deg=float(np.median([r['joint_error_deg'] for r in filtered])) if filtered else None,
                    projection_rms_median_px=float(np.median([r['conditional_clean_projection_rms_px'] for r in filtered])) if filtered else None,
                    relative_twist_median_deg=float(np.median([r['relative_twist_error_deg'] for r in filtered])) if filtered else None)
            report[arm][checkpoint]=dict(subsets=subsets,per_sample=points)
    write(RUN/'B0/tiny_fit_subsets.json',dict(results=report,
        interpretation='Loss-selected group and whole symmetry; conditional GT-pose clean projection, not inferred full-pose quality',
        weak_absolute_angle_not_required=True,retrained=False,holdout192_read=False))
    print({arm:{step:result['subsets'] for step,result in results.items()} for arm,results in report.items()})

if __name__=='__main__':main()
