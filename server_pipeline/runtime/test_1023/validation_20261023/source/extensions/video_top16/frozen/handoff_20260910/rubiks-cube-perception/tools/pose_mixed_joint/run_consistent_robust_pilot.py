"""Three predeclared consistent-objective trials on the existing diagnostic64."""
import os
for name in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'): os.environ[name]='1'
import json,time,traceback
from concurrent.futures import ProcessPoolExecutor,as_completed
from .common import RUN,load,dump
from .plateau_retention import fully_saturated

def worker(task):
    obs,gt,component,reference=task
    from .consistent_robust_refine import predict
    from .judge_cache import MemoJudge
    from tools.pose_joint_error.run_p3_baseline import sub_observation
    sub=sub_observation(obs,obs['observed_rois'][0]);values={};memo=MemoJudge(gt)
    comp=component['prediction']['candidates'];best=reference['prediction']['candidates']
    for tau in (5.,8.,12.):
        if fully_saturated(comp):
            result=dict(candidates=best,work=dict(full_checks=0,refinements=0),reason='KEEP_SATURATED_REFERENCE')
        else: result=predict(comp,sub,tau)
        ids=[c['candidate_id'] for c in result['candidates']]
        if ids==[c['candidate_id'] for c in best]: verdict=reference['judge']
        elif ids==[c['candidate_id'] for c in comp]: verdict=component['judge']
        else: verdict=memo(dict(candidates=result['candidates']))
        values['R%d'%tau]=dict(prediction=dict(candidates=result['candidates']),judge=verdict,
            work=result['work'],reason=result['reason'])
    return dict(frame_key=obs['frame_key'],variants=values)

def main():
    out=RUN/'p4/consistent_robust64_v1';out.mkdir(parents=True,exist_ok=False)
    obs=load(RUN/'p1/A11/observations.jsonl');gt={r['frame_key']:r for r in load(RUN/'p1/A11/hidden_gt.jsonl')}
    parent=RUN/'p4/full500_M_supplement_U_v1'
    component={r['frame_key']:r for r in load(parent/'components/M_supplement/results.jsonl')}
    reference={r['frame_key']:r for r in load(RUN/'p4/evidence_retention500_v1/results.jsonl')}
    dump(out/'config.json',dict(taus=[5,8,12],refine_seeds=2,max_nfev=5,
        new_full_checks_limit=32,generator_full_checks_limit=96,
        saturated_rule='retain current reference',other_inputs='component then joint robust matching/refinement/ranking',
        new_pose_sampling='none',sample='frozen p1/A11 diagnostic64',gt_in_solver=False))
    rows=[];start=time.perf_counter()
    with (out/'results.jsonl').open('w',encoding='utf-8') as handle:
        with ProcessPoolExecutor(max_workers=4) as pool:
            futures={pool.submit(worker,(o,gt[o['frame_key']],component[o['frame_key']],reference[o['frame_key']])):o['frame_key'] for o in obs}
            for future in as_completed(futures):
                key=futures[future]
                try: row=future.result()
                except Exception:
                    row=dict(frame_key=key,exception=traceback.format_exc(),variants={
                        name:dict(prediction=dict(candidates=[]),judge=dict(top16_hit=False,first_hit_rank=None))
                        for name in ('R5','R8','R12')})
                rows.append(row);handle.write(json.dumps(row,allow_nan=False)+'\n');handle.flush()
                dump(out/'status.json',dict(state='RUNNING',completed=len(rows),total=64))
    selected={o['frame_key']:reference[o['frame_key']] for o in obs}
    summary=dict(frames=len(rows),reference_hits=sum(r['judge']['top16_hit'] for r in selected.values()),
        reference_top1=sum(r['judge']['first_hit_rank']==1 for r in selected.values()),
        errors=sum('exception' in r for r in rows),elapsed_s=time.perf_counter()-start,variants={})
    for name in ('R5','R8','R12'):
        summary['variants'][name]=dict(hits=sum(r['variants'][name]['judge']['top16_hit'] for r in rows),
            top1=sum(r['variants'][name]['judge']['first_hit_rank']==1 for r in rows),
            gains=sorted(r['frame_key'] for r in rows if r['variants'][name]['judge']['top16_hit'] and not selected[r['frame_key']]['judge']['top16_hit']),
            losses=sorted(r['frame_key'] for r in rows if not r['variants'][name]['judge']['top16_hit'] and selected[r['frame_key']]['judge']['top16_hit']))
    summary['eligible_for_full_comparison']=[name for name,value in summary['variants'].items()
        if value['hits']>summary['reference_hits'] and value['top1']>=summary['reference_top1'] and not summary['errors']]
    dump(out/'summary.json',summary);dump(out/'status.json',dict(state='COMPLETE',**summary))
    print(json.dumps(summary),flush=True)
if __name__=='__main__': main()
