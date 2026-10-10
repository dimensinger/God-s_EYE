"""Paired LA_SELECT_T research evaluation, with conditional tune256 extension."""
import os
for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):os.environ[key]='1'
import cv2
import torch
from tools.pose_speedup_v031.phase01_eval import predict_traced,judge
from .select_triple import SelectTripleProposal
from .common import OLD,RUN,TUNE,CHECKPOINT,read,write,rows,digest,verify_parent

def main():
    verify_parent();cv2.setNumThreads(1);torch.set_num_threads(1)
    contract=read(RUN/'B0/output_contract.json')
    if not contract['parent_replay_pass']:raise RuntimeError('Parent replay incomplete')
    # Reviewer approval is written only after independent review has passed.
    if read(RUN/'B0/B1_PREREQUISITE_REVIEW.json')['result']!='PASS':raise RuntimeError('Review pending')
    observations=rows(TUNE/'observations.jsonl');truths=rows(TUNE/'hidden_gt.jsonl')
    index=SelectTripleProposal(CHECKPOINT);out=RUN/'B1/LA_SELECT_T'
    versions={str(p):digest(p) for p in (CHECKPOINT,TUNE/'observations.jsonl',TUNE/'hidden_gt.jsonl',
                                         __file__,__import__('pathlib').Path(__file__).with_name('select_triple.py'))}
    write(out/'config.json',dict(parent='C1',single_change='triple selection only',quality_floor=.8,
        strongest_matches=8,max_p3p_calls=4,max_refinements=4,versions=versions,holdout192_read=False))
    outcomes=[];parent=[];changes=0;groups=0
    for i,record in enumerate(observations):
        if i==64:
            gain=sum(v['top16'] for v in outcomes)-sum(v['top16'] for v in parent)
            write(out/'paired_tune64.json',summary(outcomes,parent,changes,groups))
            if gain<0:break
        path=out/'predictions'/f'{i:04d}.json'
        if path.exists():
            row=read(path)
            if row['versions']!=versions:raise RuntimeError('Resume version mismatch')
        else:
            pred,trace,stages=predict_traced(record,index)
            row=dict(frame_index=i,frame_key=record['frame_key'],variant='LA_SELECT_T',prediction=pred,
                     candidate_trace=trace,stage_ms=stages,proposal_details=index.last_details,versions=versions,error=None)
            write(path,row)
        assert row['proposal_details'].get('p3p_calls',0)<=4
        assert row['prediction'].get('work_counts',{}).get('refined_starts',0)<=4
        jp=out/'judgments'/f'{i:04d}.json'
        if jp.exists():score=read(jp)
        else:score=judge((row,truths[i]));write(jp,score)
        old=read(OLD/'phase04/C1/quality_selection/epoch_80/judgments'/f'{i:04d}.json')
        assert old['frame_key']==score['frame_key']
        outcomes.append(score);parent.append(old)
        decisions=row['proposal_details'].get('triple_selection',[])
        changes+=sum(v['changed'] for v in decisions);groups+=len(decisions)
        print('LA_SELECT_T',i,int(score['top16']),flush=True)
    write(out/('paired_tune256.json' if len(outcomes)==256 else 'stopped_after_tune64.json'),summary(outcomes,parent,changes,groups))

def summary(new,old,changed,groups):
    return dict(frames=len(new),parent_top16=sum(v['top16'] for v in old),variant_top16=sum(v['top16'] for v in new),
        parent_top1=sum(v['top1'] for v in old),variant_top1=sum(v['top1'] for v in new),
        gained=[i for i,(a,b) in enumerate(zip(new,old)) if a['top16'] and not b['top16']],
        lost=[i for i,(a,b) in enumerate(zip(new,old)) if b['top16'] and not a['top16']],
        empty=[i for i,v in enumerate(new) if v['candidates']==0],changed_triples=changed,total_groups=groups,
        reference_coverage_status='MISSING_TUNE_R_WORK',holdout192_read=False)

if __name__=='__main__':main()
