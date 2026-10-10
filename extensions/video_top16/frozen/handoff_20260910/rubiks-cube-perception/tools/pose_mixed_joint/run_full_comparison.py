"""Full corrected-data regression for one frozen, pilot-supported variant."""
import os
for name in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'): os.environ[name]='1'
import argparse,json,time,traceback,hashlib,shutil
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor,as_completed
from .common import ROOT,RUN,load,dump,csv_rows
from .portfolio_cache import solve_frame
from .judge_cache import MemoJudge

def worker(task):
    obs,gt,baseline,cfg,variant=task
    import cv2
    cv2.setNumThreads(1)
    start=time.perf_counter()
    pred=solve_frame(obs,cfg,variant,baseline_call=lambda sub,config:baseline['prediction'])
    old=baseline['prediction']['candidates'];new=pred['candidates']
    same=([c['candidate_id'] for c in old]==[c['candidate_id'] for c in new])
    result=baseline['judge'] if same else MemoJudge(gt)(pred)
    return dict(frame_key=obs['frame_key'],prediction=pred,judge=result,origin='full_comparison',
                original_candidate_order_unchanged=same,elapsed_s=time.perf_counter()-start)

def main():
    p=argparse.ArgumentParser();p.add_argument('--variant',required=True);p.add_argument('--workers',type=int,default=4);args=p.parse_args()
    pilot=RUN/'p4/finite64_v1';summary=json.loads((pilot/'summary.json').read_text())
    assert summary['errors']==0;choice=summary['variants'][args.variant]
    assert choice['hits']>summary['baseline_hits'],'No demonstrated pilot gain'
    assert choice['top1']>=summary['baseline_top1'],'Pilot Top1 regression'
    bpath=RUN/'p3/baseline_full500_v1'
    bs=json.loads((bpath/'summary.json').read_text());assert bs['completed']==500 and bs['errors']==0
    parity=json.loads((RUN/'p4/adapter_parity.json').read_text());assert parity['passed']
    data=Path(json.loads((RUN/'execution_inputs.json').read_text())['active_data'])
    obs=load(data/'observations.jsonl');om={o['frame_key']:o for o in obs}
    gt={r['frame_key']:r for r in load(data/'hidden_gt.jsonl')}
    baseline={r['frame_key']:r for r in load(bpath/'results.jsonl')}
    cfg=json.loads((RUN/'p0/baseline_config.json').read_text())
    out=RUN/'p4'/('full500_'+args.variant+'_v1');out.mkdir(parents=True,exist_ok=False)
    dump(out/'config.json',dict(variant=args.variant,legacy_config=cfg,input=str(data),
        reuse_identical_pilot=64,baseline=str(bpath),experimental_only=True,
        cross_ROI_status='unit-tested; this dataset has one ROI per frame',
        baseline_saved=True,timing_note='Saved B0 avoids repeat noise; measured extension excludes original B0 solve'))
    snapshot=out/'source_snapshot';snapshot.mkdir()
    sources=list((ROOT/'tools/pose_mixed_joint').glob('*.py'))
    for source in sources: shutil.copy2(source,snapshot/source.name)
    dump(out/'source_versions.json',{s.name:hashlib.sha256(s.read_bytes()).hexdigest() for s in sources})
    po={r['frame_key']:r for r in load(RUN/'p1/A11/observations.jsonl')}
    rows=[];done=set();start=time.perf_counter()
    def progress(state):
        s=dict(state=state,completed=len(rows),total=500,hits=sum(r['judge']['top16_hit'] for r in rows),
               errors=sum('exception' in r for r in rows),elapsed_s=time.perf_counter()-start)
        dump(out/'status.json',s);print(json.dumps(s),flush=True)
    with (out/'results.jsonl').open('w',encoding='utf-8') as f:
        for row in load(pilot/'results.jsonl'):
            k=row['frame_key'];assert om[k]==po[k]
            value=row['variants'][args.variant]
            reused=dict(frame_key=k,prediction=dict(frame_key=k,candidates=value['candidates']),
                        judge=value['judge'],origin='cached_identical_pilot')
            rows.append(reused);done.add(k);f.write(json.dumps(reused,allow_nan=False)+'\n')
        f.flush();progress('RUNNING')
        with ProcessPoolExecutor(max_workers=args.workers) as executor:
            futures={executor.submit(worker,(o,gt[o['frame_key']],baseline[o['frame_key']],cfg,args.variant)):o['frame_key'] for o in obs if o['frame_key'] not in done}
            for future in as_completed(futures):
                try: row=future.result()
                except Exception:
                    row=dict(frame_key=futures[future],exception=traceback.format_exc(),
                        prediction=dict(candidates=[]),judge=dict(top16_hit=False,first_hit_rank=None))
                rows.append(row);f.write(json.dumps(row,allow_nan=False)+'\n');f.flush()
                if len(rows)%20==0: progress('RUNNING')
    assert len({r['frame_key'] for r in rows})==500
    gains=[];losses=[];table=[]
    for r in rows:
        k=r['frame_key'];old=baseline[k]['judge'];new=r['judge']
        if new['top16_hit'] and not old['top16_hit']: gains.append(k)
        if old['top16_hit'] and not new['top16_hit']: losses.append(k)
        table.append(dict(frame_key=k,baseline_hit=old['top16_hit'],new_hit=new['top16_hit'],
            baseline_rank=old['first_hit_rank'],new_rank=new['first_hit_rank'],origin=r.get('origin','error')))
    result=dict(frames=500,variant=args.variant,baseline_hits=bs['hits'],
        hits=sum(r['judge']['top16_hit'] for r in rows),baseline_top1=bs['top1'],
        top1=sum(r['judge']['first_hit_rank']==1 for r in rows),gains=sorted(gains),losses=sorted(losses),
        errors=sum('exception' in r for r in rows),elapsed_s=time.perf_counter()-start)
    result['development_accuracy_pass']=(result['hits']>=376 and result['top1']>=bs['top1'] and not result['errors'])
    result['independent_confirmation_done']=False
    dump(out/'summary.json',result);csv_rows(out/'paired_comparison.csv',sorted(table,key=lambda r:r['frame_key']))
    progress('COMPLETE');print(json.dumps(result),flush=True)
if __name__=='__main__': main()
