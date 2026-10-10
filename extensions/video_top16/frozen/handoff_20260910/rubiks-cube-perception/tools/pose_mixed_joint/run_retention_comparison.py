"""Full fixed-input comparison of a selection-only, observation-derived rule."""
import os
for name in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'): os.environ[name]='1'
import json,time,hashlib,traceback
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor,as_completed
from .common import ROOT,RUN,load,dump,csv_rows
from .plateau_retention import fully_saturated

def worker(task):
    obs,gt,baseline,old,component=task
    import cv2
    from . import mixed_supplement,plateau_retention
    from .judge_cache import MemoJudge
    cv2.setNumThreads(1);start=time.perf_counter();previous=mixed_supplement.spread
    mixed_supplement.spread=plateau_retention.spread
    try: values,diag=mixed_supplement.predict(obs,baseline)
    finally: mixed_supplement.spread=previous
    chosen=values['M_supplement_U'];ids=[c['candidate_id'] for c in chosen['candidates']]
    old_ids=[c['candidate_id'] for c in old['prediction']['candidates']]
    component_ids=[c['candidate_id'] for c in component['prediction']['candidates']]
    if ids==old_ids: verdict=old['judge']
    elif ids==component_ids: verdict=component['judge']
    else: verdict=MemoJudge(gt)(dict(candidates=chosen['candidates']))
    return dict(frame_key=obs['frame_key'],prediction=dict(candidates=chosen['candidates']),
        judge=verdict,origin='selection_only_replay',diagnostics=diag,
        candidate_ids_unchanged=ids==old_ids,elapsed_s=time.perf_counter()-start)

def main():
    parent=RUN/'p4/full500_M_supplement_U_v1';out=RUN/'p4/evidence_retention500_v1'
    out.mkdir(parents=True,exist_ok=False)
    old={r['frame_key']:r for r in load(parent/'results.jsonl')}
    components={r['frame_key']:r for r in load(parent/'components/M_supplement/results.jsonl')}
    baseline={r['frame_key']:r for r in load(RUN/'p3/baseline_full500_v1/results.jsonl')}
    data=Path(json.loads((RUN/'execution_inputs.json').read_text())['active_data'])
    obs=load(data/'observations.jsonl');gt={r['frame_key']:r for r in load(data/'hidden_gt.jsonl')}
    affected={k for k,r in components.items() if fully_saturated(r['prediction']['candidates'])}
    dump(out/'config.json',dict(rule='fully_saturated_16_keep_zero_cost_evidence',
        zero_tolerance=1e-12,pose_generation='unchanged M_supplement_U',
        affected_frames=len(affected),candidate_limit=16,gt_routing=False,
        unchanged_outputs_reused=True,new_pose_sampling_module='WRITE_BLOCKED_NOT_CREATED'))
    dump(out/'source_versions.json',{n:hashlib.sha256((ROOT/'tools/pose_mixed_joint'/n).read_bytes()).hexdigest()
        for n in ('plateau_retention.py','mixed_supplement.py','portfolio.py','mixed_initializers.py')})
    rows=[{**old[k],'origin':'unchanged_observation_rule'} for k in sorted(old) if k not in affected]
    start=time.perf_counter()
    def progress(state):
        value=dict(state=state,completed=len(rows),total=500,
            hits=sum(r['judge']['top16_hit'] for r in rows),errors=sum('exception' in r for r in rows),
            elapsed_s=time.perf_counter()-start)
        dump(out/'status.json',value)
        if len(rows)%20==0 or state!='RUNNING': print(json.dumps(value),flush=True)
    progress('RUNNING')
    with (out/'results.jsonl').open('w',encoding='utf-8') as handle:
        for row in rows: handle.write(json.dumps(row,allow_nan=False)+'\n')
        handle.flush()
        with ProcessPoolExecutor(max_workers=4) as pool:
            futures={pool.submit(worker,(o,gt[o['frame_key']],baseline[o['frame_key']],
                old[o['frame_key']],components[o['frame_key']])):o['frame_key']
                for o in obs if o['frame_key'] in affected}
            for future in as_completed(futures):
                key=futures[future]
                try: row=future.result()
                except Exception:
                    row=dict(frame_key=key,exception=traceback.format_exc(),prediction=dict(candidates=[]),
                        judge=dict(top16_hit=False,first_hit_rank=None))
                rows.append(row);handle.write(json.dumps(row,allow_nan=False)+'\n');handle.flush()
                progress('RUNNING')
    bykey={r['frame_key']:r for r in rows}
    summary=dict(frames=len(rows),hits=sum(r['judge']['top16_hit'] for r in rows),
        top1=sum(r['judge']['first_hit_rank']==1 for r in rows),baseline_hits=333,baseline_top1=301,
        previous_hits=374,previous_top1=312,errors=sum('exception' in r for r in rows),
        affected_frames=len(affected),elapsed_s=time.perf_counter()-start,
        independent_confirmation_done=False,default_replaced=False)
    for name,reference in (('baseline',baseline),('previous',old)):
        summary[name+'_gains']=sorted(k for k,r in bykey.items()
            if r['judge']['top16_hit'] and not reference[k]['judge']['top16_hit'])
        summary[name+'_losses']=sorted(k for k,r in bykey.items()
            if not r['judge']['top16_hit'] and reference[k]['judge']['top16_hit'])
    summary['development_accuracy_pass']=len(rows)==500 and summary['hits']>=376 and summary['top1']>=301 and not summary['errors']
    dump(out/'summary.json',summary);progress('COMPLETE')
    csv_rows(out/'paired_comparison.csv',[dict(frame_key=k,baseline_hit=baseline[k]['judge']['top16_hit'],
        previous_hit=old[k]['judge']['top16_hit'],new_hit=r['judge']['top16_hit'],rank=r['judge']['first_hit_rank'])
        for k,r in sorted(bykey.items())])
    print(json.dumps(summary),flush=True)
if __name__=='__main__': main()
