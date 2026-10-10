"""Fixed-budget task-order comparison; change only unsupported mixed-point inputs."""
import os
for name in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'): os.environ[name]='1'
import argparse,json,time,traceback,hashlib
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor,as_completed
from .common import ROOT,RUN,load,dump,csv_rows

def worker(task):
    obs,gt,baseline,reference=task
    from tools.pose_joint_error.run_p3_baseline import sub_observation
    sub=sub_observation(obs,obs['observed_rois'][0]);nv=len(sub['vertices_xy']);nc=len(sub['centers_xy'])
    if nv>=4 or nc==0:
        return {**reference,'origin':'unchanged_not_mixed_entry'}
    from . import mixed_supplement,plateau_retention
    from .balanced_task_order import balanced_order
    from .judge_cache import MemoJudge
    previous=mixed_supplement.spread;mixed_supplement.spread=plateau_retention.spread
    try:
        with balanced_order(): values,diag=mixed_supplement.predict(obs,baseline)
    finally: mixed_supplement.spread=previous
    chosen=values['M_supplement_U'];ids=[c['candidate_id'] for c in chosen['candidates']]
    same=ids==[c['candidate_id'] for c in reference['prediction']['candidates']]
    verdict=reference['judge'] if same else MemoJudge(gt)(dict(candidates=chosen['candidates']))
    return dict(frame_key=obs['frame_key'],prediction=dict(candidates=chosen['candidates']),
        judge=verdict,diagnostics=diag,origin='balanced_existing_task_set',
        candidate_ids_unchanged=same)

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--scope',choices=('pilot','full'),default='pilot');args=parser.parse_args()
    full=args.scope=='full'
    if full:
        pilot=json.loads((RUN/'p4/balanced_order64_v1/summary.json').read_text())
        assert pilot['eligible_for_full_comparison'],'Pilot did not justify full comparison'
    out=RUN/('p4/full500_balanced_order_v1' if full else 'p4/balanced_order64_v1')
    out.mkdir(parents=True,exist_ok=False)
    data=Path(json.loads((RUN/'execution_inputs.json').read_text())['active_data']) if full else RUN/'p1/A11'
    obs=load(data/'observations.jsonl');truth={r['frame_key']:r for r in load(data/'hidden_gt.jsonl')}
    reference={r['frame_key']:r for r in load(RUN/'p4/evidence_retention500_v1/results.jsonl')}
    baseline={r['frame_key']:r for r in load(RUN/'p3/baseline_full500_v1/results.jsonl')}
    dump(out/'config.json',dict(scope=args.scope,change='balanced permutation of the identical P3P task set',
        route='observed vertices below 4 and at least one center',p3p_limit=192,proposal_limit=512,
        full_checks_limit=128,selector='saturated_evidence_retention',pose_model_unchanged=True,
        acceptance_unchanged=True,input=str(data),parameter_search=False))
    dump(out/'source_versions.json',{n:hashlib.sha256((ROOT/'tools/pose_mixed_joint'/n).read_bytes()).hexdigest()
        for n in ('balanced_task_order.py','plateau_retention.py','mixed_supplement.py','mixed_initializers.py')})
    rows=[];start=time.perf_counter()
    with (out/'results.jsonl').open('w',encoding='utf-8') as handle:
        with ProcessPoolExecutor(max_workers=4) as pool:
            futures={pool.submit(worker,(o,truth[o['frame_key']],baseline[o['frame_key']],reference[o['frame_key']])):o['frame_key'] for o in obs}
            for future in as_completed(futures):
                key=futures[future]
                try: row=future.result()
                except Exception:
                    row=dict(frame_key=key,exception=traceback.format_exc(),prediction=dict(candidates=[]),
                        judge=dict(top16_hit=False,first_hit_rank=None))
                rows.append(row);handle.write(json.dumps(row,allow_nan=False)+'\n');handle.flush()
                progress=dict(state='RUNNING',completed=len(rows),total=len(obs),hits=sum(r['judge']['top16_hit'] for r in rows),
                    errors=sum('exception' in r for r in rows),elapsed_s=time.perf_counter()-start)
                dump(out/'status.json',progress)
                if len(rows)%20==0: print(json.dumps(progress),flush=True)
    keys=[o['frame_key'] for o in obs];bykey={r['frame_key']:r for r in rows}
    summary=dict(frames=len(rows),scope=args.scope,hits=sum(r['judge']['top16_hit'] for r in rows),
        top1=sum(r['judge']['first_hit_rank']==1 for r in rows),errors=sum('exception' in r for r in rows),
        reference_hits=sum(reference[k]['judge']['top16_hit'] for k in keys),
        reference_top1=sum(reference[k]['judge']['first_hit_rank']==1 for k in keys),
        baseline_hits=sum(baseline[k]['judge']['top16_hit'] for k in keys),
        baseline_top1=sum(baseline[k]['judge']['first_hit_rank']==1 for k in keys),
        elapsed_s=time.perf_counter()-start,default_replaced=False,independent_confirmation_done=False)
    for name,ref in (('baseline',baseline),('reference',reference)):
        summary[name+'_gains']=sorted(k for k in keys if bykey[k]['judge']['top16_hit'] and not ref[k]['judge']['top16_hit'])
        summary[name+'_losses']=sorted(k for k in keys if not bykey[k]['judge']['top16_hit'] and ref[k]['judge']['top16_hit'])
    summary['eligible_for_full_comparison']=summary['hits']>summary['reference_hits'] and summary['top1']>=summary['baseline_top1'] and not summary['errors']
    summary['development_accuracy_pass']=full and len(rows)==500 and summary['hits']>=376 and summary['top1']>=summary['baseline_top1'] and not summary['errors']
    dump(out/'summary.json',summary);dump(out/'status.json',dict(state='COMPLETE',**summary))
    csv_rows(out/'paired_comparison.csv',[dict(frame_key=k,baseline_hit=baseline[k]['judge']['top16_hit'],
        reference_hit=reference[k]['judge']['top16_hit'],new_hit=bykey[k]['judge']['top16_hit'],
        first_rank=bykey[k]['judge']['first_hit_rank']) for k in sorted(keys)])
    print(json.dumps(summary),flush=True)
if __name__=='__main__': main()
