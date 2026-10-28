"""Selected full500 run plus its predeclared no-uncertainty component."""
import os
for name in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'): os.environ[name]='1'
import json,time,sys
from . import run_supplement_full as runner
from .mixed_supplement import predict
from .judge_cache import MemoJudge
from .common import RUN,load,dump,csv_rows

def paired_worker(task):
    obs,gt,baseline,variant=task
    assert variant=='M_supplement_U'
    import cv2
    cv2.setNumThreads(1);start=time.perf_counter()
    values,diag=predict(obs,{'prediction':baseline['prediction']});judge=MemoJudge(gt)
    original=[c['candidate_id'] for c in baseline['prediction']['candidates']]
    for value in values.values():
        value['candidates']=[{**c,'rank':i+1} for i,c in enumerate(value['candidates'])]
        same=[c['candidate_id'] for c in value['candidates']]==original
        value['judge']=baseline['judge'] if same else judge(value)
    chosen=values[variant];component=values['M_supplement']
    return dict(frame_key=obs['frame_key'],prediction=dict(candidates=chosen['candidates']),judge=chosen['judge'],
        component_prediction=dict(candidates=component['candidates']),component_judge=component['judge'],
        diagnostics=diag,elapsed_s=time.perf_counter()-start,origin='paired_selected_supplement',
        measured_full_checks=diag['generation'].get('full_checks',0)+diag['uncertainty']['full_checks'])

def main():
    assert '--variant' in sys.argv and sys.argv[sys.argv.index('--variant')+1]=='M_supplement_U'
    old=runner.worker;runner.worker=paired_worker
    try: runner.main()
    finally: runner.worker=old
    parent=RUN/'p4/full500_M_supplement_U_v1'
    primary=load(parent/'results.jsonl')
    pilot={r['frame_key']:r for r in load(RUN/'p4/supplement64_v1/results.jsonl')}
    base={r['frame_key']:r for r in load(RUN/'p3/baseline_full500_v1/results.jsonl')}
    out=parent/'components/M_supplement';out.mkdir(parents=True,exist_ok=False)
    rows=[];gains=[];losses=[];table=[]
    for r in primary:
        k=r['frame_key']
        if r.get('origin')=='cached_identical_pilot':
            value=pilot[k]['variants']['M_supplement'];pred=dict(candidates=value['candidates']);j=value['judge']
        elif 'component_prediction' in r: pred=r['component_prediction'];j=r['component_judge']
        else: pred=dict(candidates=[]);j=dict(top16_hit=False,first_hit_rank=None)
        old=base[k]['judge'];row=dict(frame_key=k,prediction=pred,judge=j,origin=r.get('origin','exception'))
        if 'exception' in r: row['exception']=r['exception']
        rows.append(row)
        if j['top16_hit'] and not old['top16_hit']: gains.append(k)
        if old['top16_hit'] and not j['top16_hit']: losses.append(k)
        table.append(dict(frame_key=k,baseline_hit=old['top16_hit'],component_hit=j['top16_hit'],
                          baseline_rank=old['first_hit_rank'],component_rank=j['first_hit_rank']))
    with (out/'results.jsonl').open('w',encoding='utf-8') as f:
        for r in rows: f.write(json.dumps(r,allow_nan=False)+'\n')
    summary=dict(frames=len(rows),variant='M_supplement',baseline_hits=sum(r['judge']['top16_hit'] for r in base.values()),
        baseline_top1=sum(r['judge']['first_hit_rank']==1 for r in base.values()),
        hits=sum(r['judge']['top16_hit'] for r in rows),top1=sum(r['judge']['first_hit_rank']==1 for r in rows),
        gains=sorted(gains),losses=sorted(losses),errors=sum('exception' in r for r in rows),
        independent_confirmation_done=False,default_replaced=False)
    summary['development_accuracy_pass']=len(rows)==500 and summary['hits']>=376 and summary['top1']>=summary['baseline_top1'] and not summary['errors']
    dump(out/'summary.json',summary);dump(out/'status.json',dict(state='COMPLETE',**summary))
    csv_rows(out/'paired_comparison.csv',sorted(table,key=lambda r:r['frame_key']))
    print(json.dumps(dict(component_summary=summary)),flush=True)
if __name__=='__main__': main()
