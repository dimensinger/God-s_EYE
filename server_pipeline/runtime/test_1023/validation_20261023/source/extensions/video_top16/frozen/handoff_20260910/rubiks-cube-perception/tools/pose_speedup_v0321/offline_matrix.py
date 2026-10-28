"""OFFLINE ONLY: fixed correspondence-CE-aligned PP/PT/TP/TT controls."""
import os
for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):os.environ[key]='1'
import json
import cv2
import numpy as np
import torch
from tools.pose_speedup_v031.c0_proposal import ProposalIndex
from tools.pose_speedup_v031.phase01 import common_axis_state
from tools.pose_speedup_v031.phase01_eval import predict_traced,judge
from tools.pose_speedup_v032.known_geometry_control import denoise
from .common import OLD,RUN,TUNE,read,write,rows,digest,verify_parent

class FrozenOutput(torch.nn.Module):
    def __init__(self,logits,angle):
        super().__init__();self.logits=torch.from_numpy(logits[None].copy());self.angle=torch.from_numpy(angle[None].copy())
    def forward(self,x,mask):return self.logits,self.angle

class OfflineProposal(ProposalIndex):
    def __init__(self,mode,logits,raw_angle,Y,A,sym):
        self.mode=mode;self.labels=np.asarray([Y[s] for s in sym])
        chosen=np.asarray([A[s] for s in sym],dtype=np.float64)
        angle=np.stack((np.sin(4*chosen),np.cos(4*chosen)),-1) if mode in ('PT','TT') else raw_angle
        self.net=FrozenOutput(logits,angle);self.last_details={};self.group=0
    def assignments(self,logits,x,mask):
        g=self.group;self.group+=1
        if self.mode in ('TP','TT'):
            return [(i,int(j),1.) for i,j in enumerate(self.labels[g,:int(mask.sum())]) if 0<=j<14]
        return ProposalIndex.assignments(logits,x,mask)
    def propose(self,record,top=4):
        self.group=0;roots=[];original=cv2.solveP3P
        def capture(*args,**kwargs):
            result=original(*args,**kwargs)
            roots.append(dict(object_points=np.asarray(args[0]).tolist(),image_points=np.asarray(args[1]).tolist(),
                roots=[dict(rvec=np.asarray(r).ravel().tolist(),tvec=np.asarray(t).ravel().tolist()) for r,t in zip(result[1],result[2])]))
            return result
        cv2.solveP3P=capture
        try:result=super().propose(record,top)
        finally:cv2.solveP3P=original
        self.last_details.update(offline_oracle=True,mode=self.mode,system_calls=roots)
        return result

def main():
    verify_parent();torch.set_num_threads(1);cv2.setNumThreads(1)
    if not read(RUN/'B0/output_contract.json')['parent_replay_pass']:raise RuntimeError('Parent replay required')
    observations=rows(TUNE/'observations.jsonl',64);truth=rows(TUNE/'hidden_gt.jsonl',64)
    outputs=np.load(RUN/'B0/parent_outputs.npz');labels=np.load(OLD/'phase04/C1/tune.npz')
    canonical=np.load(OLD/'phase04/C0/tune.npz')['Y']
    sym=read(RUN/'B0/symmetry_selection.json')['selected']
    versions={str(p):digest(p) for p in (RUN/'B0/parent_outputs.npz',RUN/'B0/symmetry_selection.json',
              OLD/'phase04/C1/tune.npz',__file__)}
    results={}
    for mode in ('PP','PT','TP','TT'):
        scores=[]
        for i in range(64):
            path=RUN/'B0/offline_oracle'/mode/f'{i:04d}.json'
            if path.exists():
                row=read(path)
                if row['versions']!=versions:raise RuntimeError('Versions differ: '+str(path))
            else:
                if mode=='PP':
                    row=read(RUN/'B0/parent_replay'/f'{i:04d}.json')
                    # Exact complete prediction identity was checked before reusing quality.
                    old=read(OLD/'phase04/C1/quality_selection/epoch_80/judgments'/f'{i:04d}.json')
                    row.update(judgment=old)
                else:
                    proposer=OfflineProposal(mode,outputs['logits'][i],outputs['raw_angles'][i],
                                             labels['Y'][i],labels['angles'][i],sym[i])
                    pred,trace,stages=predict_traced(observations[i],proposer)
                    row=dict(frame_index=i,frame_key=observations[i]['frame_key'],variant=mode,
                             prediction=pred,candidate_trace=trace,stage_ms=stages,
                             proposal_details=proposer.last_details,error=None)
                    row['judgment']=judge((row,truth[i]))
                row.update(offline_oracle=True,versions=versions,selected_symmetry=sym[i],
                           true_correspondence_weight=1. if mode in ('TP','TT') else None)
                write(path,row)
            assert row['proposal_details'].get('p3p_calls',0)<=4
            assert row['prediction'].get('work_counts',{}).get('refined_starts',0)<=4
            scores.append(row['judgment'])
            print(mode,i,int(scores[-1]['top16']),flush=True)
        results[mode]=dict(top16=sum(x['top16'] for x in scores),top1=sum(x['top1'] for x in scores),
                           successes=[i for i,x in enumerate(scores) if x['top16']])
    denoised=[]
    for i in range(64):
        if i in results['TT']['successes']:continue
        path=RUN/'B0/offline_oracle/TT_denoised_failures'/f'{i:04d}.json'
        if path.exists():row=read(path)
        else:
            q,_=common_axis_state(truth[i]['scene']);record,n=denoise(observations[i],q,canonical[i])
            proposer=OfflineProposal('TT',outputs['logits'][i],outputs['raw_angles'][i],labels['Y'][i],labels['angles'][i],sym[i])
            pred,trace,stages=predict_traced(record,proposer)
            row=dict(frame_index=i,frame_key=record['frame_key'],variant='TT_DENOISED_FAILURE',
                     prediction=pred,candidate_trace=trace,stage_ms=stages,proposal_details=proposer.last_details,
                     error=None,offline_oracle=True,selected_symmetry=sym[i],points_denoised=n,versions=versions)
            row['judgment']=judge((row,truth[i]));write(path,row)
        denoised.append(dict(frame_index=i,top16=row['judgment']['top16']))
    pairs={}
    for a in results:
        for b in results:
            if a==b:continue
            first=set(results[a]['successes']);second=set(results[b]['successes'])
            pairs[a+'->'+b]=dict(gained=sorted(second-first),lost=sorted(first-second),both=sorted(first&second))
    write(RUN/'B0/offline_oracle/oracle_matrix.json',dict(frames=64,results=results,pairs=pairs,
          denoised_TT_failures=denoised,denoised_scope='Only TT failures, not a full clean set',
          offline_oracle=True,reference_coverage_status='MISSING_TUNE_R_WORK',holdout192_read=False))
    print('MATRIX_COMPLETE',json.dumps(results),flush=True)

if __name__=='__main__':main()
