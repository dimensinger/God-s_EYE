"""Known-data full inference with durable predictions and separate judging."""
import os
for name in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[name]='1'
import argparse, hashlib, json, time
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed
from .common import ROOT,HISTORY,RUN,load,dump,status
from .result_journal import Journal
from .regression import signature
from .pipeline_variants import invoke

def worker(task):
    index,record,truth,reference,cfg,variant,out=task
    import cv2
    cv2.setNumThreads(1)
    from tools.pose_mixed_joint.judge_cache import MemoJudge
    from tools.pose_mixed_joint.confirmation_shared_eval import audit
    from tools.pose_joint_error.run_p3_baseline import sub_observation
    journal=Journal(Path(out)/'frames'/('%04d.jsonl'%index))
    measured=journal.call('inference',lambda:invoke(record,cfg,variant))
    if measured['state']=='COMPLETE':
        pred=measured['result']['prediction']
        def judge():
            if signature(pred)==signature(reference['prediction']):
                return reference['judge']
            return MemoJudge(truth)(pred)
        journal.call('judge',judge)
        sub=sub_observation(record,record['observed_rois'][0])
        journal.call('audit',lambda:audit(pred,sub))
    row=dict(frame_key=record['frame_key'],variant=variant,stages=journal.completed,
             reference_judge=reference['judge'],cached_baseline=False)
    dump(Path(out)/'frames'/('%04d.json'%index),row)
    return row

def verdict(row):
    return row.get('stages',{}).get('judge',{}).get('result',{})

def summarize(rows):
    return dict(completed=len(rows),hits=sum(verdict(r).get('top16_hit',False) for r in rows),
        top1=sum(verdict(r).get('first_hit_rank')==1 for r in rows),
        reference_hits=sum(r['reference_judge']['top16_hit'] for r in rows),
        reference_top1=sum(r['reference_judge']['first_hit_rank']==1 for r in rows),
        gains=sorted(r['frame_key'] for r in rows if verdict(r).get('top16_hit',False)
                     and not r['reference_judge']['top16_hit']),
        losses=sorted(r['frame_key'] for r in rows if r['reference_judge']['top16_hit']
                      and not verdict(r).get('top16_hit',False)),
        errors=sum(e['state']=='FAILED' for r in rows for e in r['stages'].values()))

def reference_rows(scope,variant):
    full='known512' if scope=='known512' else 'development'
    if variant=='R_work':
        rows=load(RUN/'s0'/('regression_'+full+'_v1')/'results.jsonl')
        return {r['frame_key']:dict(prediction=r['stages']['new_prediction']['result'],
            judge=r['stages']['new_judge']['result']) for r in rows}
    parent=RUN/'s1'/('r_work_'+full+'_v1')
    summary=json.loads((parent/'summary.json').read_text())
    if not summary['passed']: raise RuntimeError('R_work has not passed full regression')
    return {r['frame_key']:dict(prediction=r['stages']['inference']['result']['prediction'],
        judge=verdict(r)) for r in load(parent/'results.jsonl')}

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--variant',choices=['R_work','V_J'],required=True)
    parser.add_argument('--scope',choices=['diag12','diag64','development','known512'],required=True)
    parser.add_argument('--workers',type=int,choices=[1,2,4,6],default=6)
    args=parser.parse_args();stage='S1' if args.variant=='R_work' else 'S2'
    stable=json.loads((RUN/'s0/stable_reference.json').read_text())
    versions=dict(stable['source_versions'])
    for name in ('work_count_reference.py','pipeline_variants.py','analytic_refine.py','pipeline_regression.py'):
        p=ROOT/'tools/pose_speedup_v01'/name
        versions[str(p)]=hashlib.sha256(p.read_bytes()).hexdigest()
    for name,digest in stable['source_versions'].items():
        if hashlib.sha256(Path(name).read_bytes()).hexdigest()!=digest:
            raise RuntimeError('Stable reference changed: '+name)
    data=HISTORY/'p5/confirmation512_v1' if args.scope=='known512' else Path(
        json.loads((HISTORY/'execution_inputs.json').read_text())['active_data'])
    records=load(data/'observations.jsonl');truth={r['frame_key']:r for r in load(data/'hidden_gt.jsonl')}
    if args.scope=='diag12':
        keys=set(json.loads((RUN/'s1/reference12_v1/timing_manifest.json').read_text())['frames'])
        records=[r for r in records if r['frame_key'] in keys]
    if args.scope=='diag64':
        keys={r['frame_key'] for r in load(HISTORY/'p1/A11/observations.jsonl')}
        records=[r for r in records if r['frame_key'] in keys]
    references=reference_rows(args.scope,args.variant)
    out=RUN/stage.lower()/(args.variant.lower()+'_'+args.scope+'_v1')
    out.mkdir(parents=True,exist_ok=True)
    manifest=dict(variant=args.variant,scope=args.scope,source_versions=versions,
        frames=[r['frame_key'] for r in records],workers=args.workers,
        legacy_config=stable['legacy_config'],local_sweep_mode='count_only_max4',
        cached_baseline=False,known_data_regression=True,latency_claim=False)
    if (out/'config.json').exists():
        if json.loads((out/'config.json').read_text())!=manifest:
            raise RuntimeError('Resume configuration differs')
    else: dump(out/'config.json',manifest)
    rows=[];tasks=[]
    for i,r in enumerate(records):
        target=out/'frames'/('%04d.json'%i)
        if target.exists(): rows.append(json.loads(target.read_text(encoding='utf-8')))
        else: tasks.append((i,r,truth[r['frame_key']],references[r['frame_key']],
                            stable['legacy_config'],args.variant,str(out)))
    status(stage,'FULL_INFERENCE_REGRESSION_RUNNING',variant=args.variant,scope=args.scope,
           completed=len(rows),total=len(records),default_replaced=False)
    started=time.perf_counter()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for future in as_completed([pool.submit(worker,t) for t in tasks]):
            rows.append(future.result());progress=summarize(rows)
            dump(out/'status.json',dict(state='RUNNING',total=len(records),**progress))
            if len(rows)%16==0: print(json.dumps(progress),flush=True)
    rows.sort(key=lambda r:r['frame_key'])
    with (out/'results.jsonl').open('w',encoding='utf-8') as handle:
        for r in rows: handle.write(json.dumps(r,allow_nan=False)+'\n')
    summary=summarize(rows)
    summary.update(total=len(records),variant=args.variant,scope=args.scope,
        elapsed_s=time.perf_counter()-started,cached_baseline=False,
        independent_confirmation=False,default_replaced=False,latency_claim=False)
    summary['source_versions_unchanged']=all(hashlib.sha256(Path(p).read_bytes()).hexdigest()==h
                                             for p,h in versions.items())
    summary['passed']=(len(rows)==len(records) and len({r['frame_key'] for r in rows})==len(rows)
        and not summary['errors'] and not summary['losses']
        and summary['top1']>=summary['reference_top1'] and summary['source_versions_unchanged'])
    dump(out/'summary.json',summary)
    dump(out/'status.json',dict(state='COMPLETE',**summary))
    status(stage,'FULL_INFERENCE_REGRESSION_COMPLETE',summary=summary)
    print(json.dumps(summary),flush=True)
if __name__=='__main__': main()
