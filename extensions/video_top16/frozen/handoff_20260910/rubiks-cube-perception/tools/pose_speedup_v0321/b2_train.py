"""Paired angle-head control and geometry-loss experiment; fixed checkpoint evaluation."""
import os
for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):os.environ[key]='1'
import json
import re
import time
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import cv2
import numpy as np
import torch
from torch.nn import functional as F
from tools.pose_speedup_v031.phase04_c1_train import tensors
from tools.pose_speedup_v031.phase04_data import sources,encode_observation
from tools.pose_speedup_v031.c0_proposal import ProposalIndex
from tools.pose_speedup_v031.phase01_eval import predict_traced,judge
from tools.pose_speedup_v03.l0_solver import predict
from tools.pose_mixed_joint.geometry_adapter import axial_symmetries
from .common import OLD,RUN,TUNE,CHECKPOINT,read,write,rows,digest,verify_parent
from .b0_learning import network,tables
from .geometry_loss import geometry_table

OUT=RUN/'B2';SEED=2026092612

def evaluate(name,checkpoint,epoch):
    destination=OUT/name/'evaluation'/f'epoch_{epoch:03d}'
    version=digest(checkpoint)
    if (destination/'summary.json').exists():
        result=read(destination/'summary.json')
        if result['checkpoint_digest']!=version:raise RuntimeError('Checkpoint changed')
        return result
    observations=rows(TUNE/'observations.jsonl');truths=rows(TUNE/'hidden_gt.jsonl')
    index=ProposalIndex(checkpoint);tasks=[];times=[]
    for i,obs in enumerate(observations):
        p=destination/'predictions'/f'{i:04d}.json'
        if p.exists():
            row=read(p)
            if row['checkpoint_digest']!=version:raise RuntimeError('Prediction checkpoint changed')
        else:
            pred,trace,stages=predict_traced(obs,index)
            row=dict(frame_index=i,frame_key=obs['frame_key'],variant=name,prediction=pred,candidate_trace=trace,
                     stage_ms=stages,proposal_details=index.last_details,error=None,checkpoint_digest=version)
            write(p,row)
        assert row['proposal_details'].get('p3p_calls',0)<=4
        assert row['prediction'].get('work_counts',{}).get('refined_starts',0)<=4
        times.append(row['prediction']['timings']['total_ms'])
        if not (destination/'judgments'/f'{i:04d}.json').exists():tasks.append((i,row,truths[i]))
    # Only offline judgments are parallel. All timed prediction calls above were sequential.
    with ProcessPoolExecutor(max_workers=4) as pool:
        for i,result in pool.map(judge_task,tasks):write(destination/'judgments'/f'{i:04d}.json',result)
    scores=[read(destination/'judgments'/f'{i:04d}.json') for i in range(256)]
    parent=[read(OLD/'phase04/C1/quality_selection/epoch_80/judgments'/f'{i:04d}.json') for i in range(256)]
    result=dict(epoch=epoch,checkpoint_digest=version,frames=256,top16=sum(v['top16'] for v in scores),top1=sum(v['top1'] for v in scores),
        tune64_top16=sum(v['top16'] for v in scores[:64]),timely100=sum(v['top16'] and t<=100 for v,t in zip(scores,times)),
        p95_ms=float(np.percentile(times,95)),gained=[i for i in range(256) if scores[i]['top16'] and not parent[i]['top16']],
        lost=[i for i in range(256) if parent[i]['top16'] and not scores[i]['top16']],
        reference_coverage_status='MISSING_TUNE_R_WORK',timing_scope='checkpoint selection only; formal alternating timing later')
    write(destination/'summary.json',result);return result

def judge_task(task):
    cv2.setNumThreads(1);torch.set_num_threads(1)
    i,row,truth=task;return i,judge((row,truth))

def self_generated(data,meta):
    path=OUT/'self_generated_conditions.npz'
    if path.exists():return {k:torch.from_numpy(v.copy()).float() if k!='valid' else torch.from_numpy(v.copy()) for k,v in np.load(path).items()}
    index=ProposalIndex(CHECKPOINT);R=meta['R'].numpy().copy();t=meta['t'].numpy().copy();valid=np.zeros(16384,bool)
    offset=0;records=[]
    for root in sources():
        with (root/'observations.jsonl').open(encoding='utf-8') as stream:
            for line in stream:
                i=offset;offset+=1
                if i%4!=3:continue
                record=json.loads(line);saved=OUT/'self_generated'/f'{i:05d}.json'
                if saved.exists():item=read(saved)
                else:
                    pred=predict(record,index);item=dict(training_index=i,prediction=pred,valid=False,selection='parent first returned candidate, observation-side ranking only')
                    if pred['candidates']:
                        candidate=pred['candidates'][0];match=re.search(r'C0_group([0-3])',candidate.get('source_key',''))
                        if match:
                            g=int(match.group(1));x,m,_,_=encode_observation(record)
                            with torch.no_grad():logits,_=index.net(torch.from_numpy(x[None]),torch.from_numpy(m[None]))
                            p=logits[0,:,g].clone()
                            for j in range(int(m.sum())):
                                if x[j,5]>.5:p[j,8:14]=-1e4
                                else:p[j,:8]=-1e4
                            ce=[float(F.cross_entropy(p[m],data[1][i,s,m])) for s in range(8)]
                            s=int(np.argmin(ce))
                            canonical_R=cv2.Rodrigues(np.asarray(candidate['rvec']))[0]@axial_symmetries()[s]
                            item.update(valid=True,parent_group=g,training_alignment_symmetry=s,
                                        R_canonical=canonical_R.tolist(),t=candidate['tvec'])
                    write(saved,item)
                if item['valid']:R[i]=item['R_canonical'];t[i]=item['t'];valid[i]=True
                if i%256==255:print('SELF_CONDITION',i,flush=True)
    np.savez_compressed(path,R=R,t=t,valid=valid)
    write(OUT/'self_generated_summary.json',dict(assigned_samples=4096,valid=int(valid.sum()),missing=int(4096-valid.sum()),
          parent_selection_uses_gt=False,training_symmetry_alignment_uses_labels=True,missing_terms_not_replaced_by_GT=True))
    return dict(R=torch.from_numpy(R).float(),t=torch.from_numpy(t).float(),valid=torch.from_numpy(valid))

def key(result):return (result['top16'],result['top1'],result['timely100'],-result['p95_ms'],-result['epoch'])

def main():
    verify_parent();torch.set_num_threads(1);cv2.setNumThreads(1)
    if read(RUN/'B1/LA_SELECT_T/REVIEW.json')['result']!='PASS':raise RuntimeError('B1 review required')
    if read(OUT/'geometry_checks.json')['result']!='PASS':raise RuntimeError('New geometry checks required')
    versions={str(p):digest(p) for p in (CHECKPOINT,OLD/'phase04/C1/train.npz',OUT/'train_geometry.npz',
        Path(__file__),Path(__file__).with_name('geometry_loss.py'),Path(__file__).with_name('b0_learning.py'))}
    contract=OUT/'run_contract.json'
    if contract.exists() and read(contract)['versions']!=versions:raise RuntimeError('Training implementation or data changed')
    write(contract,dict(versions=versions,variants=['LA_CTRL_ANGLE','LA_GEO'],seed=SEED,
        batch_size=128,epochs=120,checkpoint_interval=20,learning_rate=.001,weight_decay=.0001,
        frozen=['local','point'],original_loss_weights=[1.,.2,.1],added_geometry_weight=.1,
        condition_schedule='epochs1-60 true pose;61-120 fixed modulo4 ratio GT1/2 perturb1/4 self1/4',
        perturb_rotation_std_deg=2.,perturb_translation_std_depth_fraction=.005,
        self_condition_alignment='observation-selected frozen parent top1 pose, training correspondence CE chooses coordinate interpretation only',
        holdout192_read=False))
    data=tensors(OLD/'phase04/C1/train.npz');metadata=np.load(OUT/'train_geometry.npz')
    meta={k:torch.from_numpy(v).float() for k,v in metadata.items()}
    rng=np.random.default_rng(SEED)
    perturb_R=np.stack([cv2.Rodrigues(v)[0] for v in rng.normal(0,np.deg2rad(2),(16384,3))])
    pR=torch.from_numpy(np.einsum('nij,njk->nik',metadata['R'],perturb_R)).float()
    pt=meta['t']+torch.from_numpy(rng.normal(size=(16384,3))*.005*metadata['t'][:,2,None]).float()
    self_meta=None
    for name in ('LA_CTRL_ANGLE','LA_GEO'):
        folder=OUT/name;folder.mkdir(parents=True,exist_ok=True)
        torch.manual_seed(SEED);net=network()
        for parameter in net.local.parameters():parameter.requires_grad_(False)
        for parameter in net.point.parameters():parameter.requires_grad_(False)
        optimizer=torch.optim.AdamW(net.angle.parameters(),lr=1e-3,weight_decay=1e-4)
        order_rng=torch.Generator().manual_seed(SEED);history=[];evaluations=[];best=None;stale=0
        with torch.no_grad():frozen_points=net(data[0][:64],data[2][:64])[0].clone()
        resume=folder/'resume.pt';start=1
        if resume.exists():
            state=torch.load(resume,map_location='cpu',weights_only=False)
            net.load_state_dict(state['network']);optimizer.load_state_dict(state['optimizer']);order_rng.set_state(state['rng'])
            history=state['history'];evaluations=state['evaluations'];best=state['best'];stale=state['stale'];start=state['next_epoch']
        if (folder/'selected.json').exists():continue
        for epoch in range(start,121):
            if epoch>60 and name=='LA_GEO' and self_meta is None:self_meta=self_generated(data,meta)
            order=torch.randperm(16384,generator=order_rng);aggregate=[];condition_losses={k:[] for k in ('truth','perturbed','self')};missing=0
            for begin in range(0,16384,128):
                ids=order[begin:begin+128];batch=tuple(t[ids] for t in data);local={k:v[ids] for k,v in meta.items()}
                optimizer.zero_grad(set_to_none=True);logits,raw=net(batch[0],batch[2]);old=tables(logits,raw,batch)['joint']
                if name=='LA_GEO':
                    R=local['R'].clone();t=local['t'].clone();valid=torch.ones(len(ids),dtype=torch.bool);types=torch.zeros(len(ids),dtype=torch.long)
                    if epoch>60:
                        perturbed=ids%4==2;generated=ids%4==3;types[perturbed]=1;types[generated]=2
                        R[perturbed]=pR[ids[perturbed]];t[perturbed]=pt[ids[perturbed]]
                        R[generated]=self_meta['R'][ids[generated]];t[generated]=self_meta['t'][ids[generated]]
                        valid[generated]=self_meta['valid'][ids[generated]]
                    geo,info=geometry_table(raw,batch,local,R,t,valid);total=old+.1*geo
                    missing+=int((~valid).sum())
                    for typ,k in enumerate(('truth','perturbed','self')):
                        mask=(types==typ)&valid
                        if mask.any():condition_losses[k].append(float(geo[mask].detach().mean()))
                else:total=old
                loss=total.reshape(len(ids),-1).min(1).values.mean();loss.backward();optimizer.step();aggregate.append(float(loss.detach()))
            with torch.no_grad():assert torch.equal(frozen_points,net(data[0][:64],data[2][:64])[0])
            record=dict(epoch=epoch,loss=float(np.mean(aggregate)),conditional_geometry_mean={k:float(np.mean(v)) if v else None for k,v in condition_losses.items()},missing_self_conditions=missing)
            history.append(record);write(folder/'curve.json',history)
            if epoch%20==0:
                checkpoint=folder/'checkpoints'/f'epoch_{epoch:03d}.pt';checkpoint.parent.mkdir(parents=True,exist_ok=True);torch.save(net.state_dict(),checkpoint)
                result=evaluate(name,checkpoint,epoch);evaluations.append(result);print('CHECKPOINT',name,json.dumps(result),flush=True)
                if best is None or key(result)>key(best):best=result;stale=0
                else:stale+=1
            torch.save(dict(network=net.state_dict(),optimizer=optimizer.state_dict(),rng=order_rng.get_state(),history=history,evaluations=evaluations,best=best,stale=stale,next_epoch=epoch+1),resume)
            if epoch%20==0 and stale>=3:break
        chosen=folder/'checkpoints'/f"epoch_{best['epoch']:03d}.pt"
        write(folder/'selected.json',dict(selected=best,checkpoint=str(chosen),evaluations=evaluations,
            max_epochs=120,epochs_completed=len(history),frozen_point_outputs_exact=True,seed=SEED,
            extension40='not preregistered, therefore not used',holdout192_read=False))
    print('B2_TRAINING_COMPLETE',flush=True)

if __name__=='__main__':main()
