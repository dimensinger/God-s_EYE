"""Capture complete parent outputs, then verify batch-one parent replay.

Reads public tune only. No held-out validation input is opened.
"""
import os
import json
for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):
    os.environ[key]='1'
import cv2
import numpy as np
import torch
from torch.nn import functional as F
from tools.pose_speedup_v031.c0_proposal import ProposalIndex
from tools.pose_speedup_v031.phase04_data import encode_observation
from tools.pose_speedup_v031.phase01_eval import predict_traced
from .common import OLD,RUN,CHECKPOINT,TUNE,read,write,rows,verify_parent,signature,digest

def capture():
    verify_parent();cv2.setNumThreads(1);torch.set_num_threads(1)
    observations=rows(TUNE/'observations.jsonl')
    index=ProposalIndex(CHECKPOINT)
    out=RUN/'B0';out.mkdir(parents=True,exist_ok=True)
    destination=out/'parent_outputs.npz'
    if destination.exists():
        data=np.load(destination)
        contract=out/'output_contract.json'
        if contract.exists() and 'cached_output_digest' in read(contract):
            saved=read(contract)
            if saved['cached_output_digest']!=digest(destination) or saved['observations_digest']!=digest(TUNE/'observations.jsonl'):
                raise RuntimeError('Cached output or observation changed')
        for i,record in enumerate(observations):
            x,m,_,_=encode_observation(record)
            if not(np.array_equal(data['X'][i],x) and np.array_equal(data['mask'][i],m)):
                raise RuntimeError('Cached encoded input differs')
        return observations,index,data
    logits=[];raw=[];masks=[];xs=[]
    for record in observations:
        x,m,_,_=encode_observation(record)
        with torch.no_grad():
            p,a=index.net(torch.from_numpy(x[None]),torch.from_numpy(m[None]))
        logits.append(p[0].numpy());raw.append(a[0].numpy());masks.append(m);xs.append(x)
    np.savez_compressed(destination,logits=np.asarray(logits),raw_angles=np.asarray(raw),
                        mask=np.asarray(masks),X=np.asarray(xs))
    return observations,index,np.load(destination)

def main():
    obs,index,data=capture()
    # Full inference is replayed only for the 64 public tuning observations.
    differences=[];checks=[]
    for i in range(64):
        path=RUN/'B0/parent_replay'/f'{i:04d}.json'
        old=read(OLD/'phase04/C1/quality_selection/epoch_80/predictions'/f'{i:04d}.json')
        if path.exists():row=read(path)
        else:
            pred,trace,stages=predict_traced(obs[i],index)
            row=dict(frame_index=i,frame_key=obs[i]['frame_key'],variant='C1',
                     prediction=pred,candidate_trace=trace,proposal_details=index.last_details,
                     stage_ms=stages,error=None)
            write(path,row)
        equal=signature(row['prediction'])==signature(old['prediction'])
        old_groups=old.get('proposal_details',{}).get('groups',[])
        group_equal=json.loads(json.dumps(row['proposal_details'].get('groups',[])))==old_groups
        trace_equal=row['candidate_trace']==old['candidate_trace']
        checks.append(dict(frame_index=i,complete_prediction_equal=equal,group_details_equal=group_equal,complete_trace_equal=trace_equal))
        if not(equal and group_equal and trace_equal):differences.append(i)
    raw=data['raw_angles'];decoded=np.degrees(np.arctan2(raw[...,0],raw[...,1])/4)
    length=np.linalg.norm(raw,axis=-1)
    write(RUN/'B0/decoded_angles.json',dict(degrees=decoded.tolist(),raw_vector_lengths=length.tolist(),
          scope='all 256 public tune frames, four groups, two layers'))
    with np.load(OLD/'phase04/C1/tune.npz') as labels:
        Y=labels['Y'];A=labels['angles'];M=labels['mask'];X=labels['X']
    chosen=[];errors=[]
    for i in range(256):
        p=torch.from_numpy(data['logits'][i].copy())
        for j in range(int(M[i].sum())):
            if X[i,j,5]>.5:p[j,:,8:14]=-1e4
            else:p[j,:,:8]=-1e4
        ce=[]
        for g in range(4):
            scores=[]
            for s in range(8):
                scores.append(float(F.cross_entropy(p[M[i],g],torch.from_numpy(Y[i,s,M[i]]))))
            ce.append(int(np.argmin(scores)))
        chosen.append(ce)
        desired=np.degrees(A[i,np.asarray(ce)])
        errors.append(np.abs((decoded[i]-desired+45)%90-45))
    errors=np.asarray(errors)
    write(RUN/'B0/symmetry_selection.json',dict(rule='minimum masked correspondence cross entropy; first index breaks ties',
          selected=chosen,offline_oracle=True,selected_before_geometric_judgment=True))
    write(RUN/'B0/output_contract.json',dict(public_tune_rows=256,batch_size=1,
          cached_output_digest=digest(RUN/'B0/parent_outputs.npz'),observations_digest=digest(TUNE/'observations.jsonl'),
          parent_versions=verify_parent(),replay_checks=checks,mismatched_frames=differences,
          floating_tolerance=0,complete_raw_logits=True,complete_unnormalized_angle_vectors=True,
          holdout192_read=False,parent_replay_pass=not differences))
    write(RUN/'B0/angle_initial_summary.json',dict(
          vector_length_quantiles=np.quantile(length,[0,.1,.5,.9,1],axis=0).tolist(),
          decoded_degree_quantiles=np.quantile(decoded,[0,.1,.5,.9,1],axis=0).tolist(),
          ce_aligned_group_joint_5deg=(errors.max(-1)<=5).mean(0).tolist(),
          ce_aligned_group_joint_10deg=(errors.max(-1)<=10).mean(0).tolist(),
          ce_aligned_any_group_joint_5deg=float((errors.max(-1)<=5).any(-1).mean()),
          ce_aligned_any_group_joint_10deg=float((errors.max(-1)<=10).any(-1).mean()),
          offline_label_alignment=True,holdout192_read=False))
    print('PARENT_REPLAY',len(checks),'mismatches',differences,flush=True)
    if differences:raise RuntimeError('Parent replay differs; resolve before any dependent experiment')

if __name__=='__main__':main()
