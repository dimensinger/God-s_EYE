"""Full500 confirmation of a single preselected supplement development variant."""
import os
for name in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'): os.environ[name]='1'
import argparse,json,time,traceback,hashlib,shutil
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor,as_completed
from .common import ROOT,RUN,load,dump,csv_rows
from .mixed_supplement import predict
from .judge_cache import MemoJudge

def worker(task):
    obs,gt,baseline,variant=task
    import cv2
    cv2.setNumThreads(1);start=time.perf_counter()
    values,diag=predict(obs,{'prediction':baseline['prediction']})
    value=values[variant];value['candidates']=[{**c,'rank':i+1} for i,c in enumerate(value['candidates'])]
    same=[c['candidate_id'] for c in value['candidates']]==[c['candidate_id'] for c in baseline['prediction']['candidates']]
    judge=baseline['judge'] if same else MemoJudge(gt)(value)
    return dict(frame_key=obs['frame_key'],prediction=dict(candidates=value['candidates']),judge=judge,
        diagnostics=diag,elapsed_s=time.perf_counter()-start,origin='full_selected_supplement',
        measured_full_checks=diag['generation'].get('full_checks',0)+diag['uncertainty']['full_checks'])

def main():
    p=argparse.ArgumentParser();p.add_argument('--variant',required=True,choices=('M_supplement','M_supplement_U'))
    p.add_argument('--workers',type=int,default=4);args=p.parse_args()
    pilot=RUN/'p4/supplement64_v1';ps=json.loads((pilot/'summary.json').read_text())
    choice=ps['variants'][args.variant]
    assert not ps['errors'] and choice['hits']>ps['baseline_hits'] and choice['top1']>=ps['baseline_top1']
    hashes=json.loads((pilot/'source_versions.json').read_text())
    for name in ('mixed_supplement.py','generation_pool.py','mixed_initializers.py','mixed_refine.py',
                 'vertex_only.py','portfolio.py','portfolio_cache.py','geometry_adapter.py','candidate_helpers.py'):
        assert hashlib.sha256((ROOT/'tools/pose_mixed_joint'/name).read_bytes()).hexdigest()==hashes[name]
    bp=RUN/'p3/baseline_full500_v1';bs=json.loads((bp/'summary.json').read_text())
    assert bs['completed']==500 and not bs['errors']
    baseline={r['frame_key']:r for r in load(bp/'results.jsonl')}
    data=Path(json.loads((RUN/'execution_inputs.json').read_text())['active_data'])
    obs=load(data/'observations.jsonl');om={o['frame_key']:o for o in obs}
    gt={r['frame_key']:r for r in load(data/'hidden_gt.jsonl')}
    po={r['frame_key']:r for r in load(RUN/'p1/A11/observations.jsonl')}
    pg={r['frame_key']:r for r in load(RUN/'p1/A11/hidden_gt.jsonl')}
    out=RUN/'p4'/('full500_'+args.variant+'_v1');out.mkdir(parents=True,exist_ok=False)
    dump(out/'config.json',dict(variant=args.variant,input=str(data),baseline=str(bp),
        reused_identical_pilot=64,selection='preselected from supplement64 only',
        evaluation_only='Both supplement proposals computed; actual extra work fully reported',
        population='corrected simulated geometry with empirical errors, not independent real video'))
    rows=[];done=set();start=time.perf_counter()
    def progress(state):
        result=dict(state=state,completed=len(rows),total=500,hits=sum(r['judge']['top16_hit'] for r in rows),
                    errors=sum('exception' in r for r in rows),elapsed_s=time.perf_counter()-start)
        dump(out/'status.json',result);print(json.dumps(result),flush=True)
    with (out/'results.jsonl').open('w',encoding='utf-8') as f:
        for row in load(pilot/'results.jsonl'):
            k=row['frame_key'];assert po[k]==om[k] and pg[k]['scene']==gt[k]['scene']
            value=row['variants'][args.variant]
            r=dict(frame_key=k,prediction=dict(candidates=value['candidates']),judge=value['judge'],
                   diagnostics=row['diagnostics'],origin='cached_identical_pilot')
            rows.append(r);done.add(k);f.write(json.dumps(r,allow_nan=False)+'\n')
        f.flush();progress('RUNNING')
        with ProcessPoolExecutor(max_workers=args.workers) as executor:
            futures={executor.submit(worker,(o,gt[o['frame_key']],baseline[o['frame_key']],args.variant)):o['frame_key'] for o in obs if o['frame_key'] not in done}
            for future in as_completed(futures):
                try: r=future.result()
                except Exception:
                    r=dict(frame_key=futures[future],exception=traceback.format_exc(),prediction=dict(candidates=[]),
                           judge=dict(top16_hit=False,first_hit_rank=None))
                rows.append(r);f.write(json.dumps(r,allow_nan=False)+'\n');f.flush()
                if len(rows)%20==0: progress('RUNNING')
    assert len({r['frame_key'] for r in rows})==500
    gains=[];losses=[];table=[]
    for r in rows:
        k=r['frame_key'];old=baseline[k]['judge'];new=r['judge']
        if new['top16_hit'] and not old['top16_hit']: gains.append(k)
        if old['top16_hit'] and not new['top16_hit']: losses.append(k)
        table.append(dict(frame_key=k,baseline_hit=old['top16_hit'],new_hit=new['top16_hit'],
                          baseline_rank=old['first_hit_rank'],new_rank=new['first_hit_rank']))
    result=dict(frames=500,variant=args.variant,baseline_hits=bs['hits'],
        hits=sum(r['judge']['top16_hit'] for r in rows),baseline_top1=bs['top1'],
        top1=sum(r['judge']['first_hit_rank']==1 for r in rows),gains=sorted(gains),losses=sorted(losses),
        errors=sum('exception' in r for r in rows),elapsed_s=time.perf_counter()-start,
        independent_confirmation_done=False,default_replaced=False)
    result['development_accuracy_pass']=result['hits']>=376 and result['top1']>=bs['top1'] and not result['errors']
    dump(out/'summary.json',result);csv_rows(out/'paired_comparison.csv',sorted(table,key=lambda r:r['frame_key']))
    progress('COMPLETE');print(json.dumps(result),flush=True)
if __name__=='__main__': main()
