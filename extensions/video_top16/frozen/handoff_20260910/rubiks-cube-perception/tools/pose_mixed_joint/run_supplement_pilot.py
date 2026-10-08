"""Two predeclared residual-gap supplement configurations on fixed64."""
import os
for name in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'): os.environ[name]='1'
import argparse,json,time,traceback,hashlib,shutil
from concurrent.futures import ProcessPoolExecutor,as_completed
from .common import ROOT,RUN,load,dump
from .mixed_supplement import predict
from .judge_cache import MemoJudge
NAMES=('M_supplement','M_supplement_U')

def worker(task):
    obs,gt,baseline=task
    import cv2
    cv2.setNumThreads(1);start=time.perf_counter()
    values,diagnostics=predict(obs,baseline);judge=MemoJudge(gt)
    original=[c['candidate_id'] for c in baseline['prediction']['candidates']]
    for value in values.values():
        value['candidates']=[{**c,'rank':i+1} for i,c in enumerate(value['candidates'])]
        same=[c['candidate_id'] for c in value['candidates']]==original
        value['judge']=baseline['judge'] if same else judge(value)
    return dict(frame_key=obs['frame_key'],variants=values,diagnostics=diagnostics,
                elapsed_s=time.perf_counter()-start,unique_evaluated_poses=judge.renders)

def main():
    p=argparse.ArgumentParser();p.add_argument('--workers',type=int,default=2);args=p.parse_args()
    tests=sorted((RUN/'independent_geometry_tests').glob('run*/summary.json'))
    assert json.loads(tests[-1].read_text())['passed']
    out=RUN/'p4/supplement64_v1';out.mkdir(parents=True,exist_ok=False)
    dump(out/'config.json',dict(variants=NAMES,trigger='blocked OR (centers>=2 AND best_support<observations)',
        fixed_sample='p1/A11',baseline='p1/baseline',generation_full_checks=96,
        additional_weak_checks=24,default_solver_unchanged=True))
    sources=list((ROOT/'tools/pose_mixed_joint').glob('*.py'));snapshot=out/'source_snapshot';snapshot.mkdir()
    for source in sources: shutil.copy2(source,snapshot/source.name)
    dump(out/'source_versions.json',{s.name:hashlib.sha256(s.read_bytes()).hexdigest() for s in sources})
    obs=load(RUN/'p1/A11/observations.jsonl');gt={r['frame_key']:r for r in load(RUN/'p1/A11/hidden_gt.jsonl')}
    baseline={r['frame_key']:r for r in load(RUN/'p1/baseline/results.jsonl') if r['condition']=='A11'}
    rows=[];start=time.perf_counter()
    with (out/'results.jsonl').open('w',encoding='utf-8') as f:
        with ProcessPoolExecutor(max_workers=args.workers) as executor:
            futures={executor.submit(worker,(o,gt[o['frame_key']],baseline[o['frame_key']])):o['frame_key'] for o in obs}
            for future in as_completed(futures):
                try: row=future.result()
                except Exception: row=dict(frame_key=futures[future],exception=traceback.format_exc())
                rows.append(row);f.write(json.dumps(row,allow_nan=False)+'\n');f.flush()
                if len(rows)%8==0:
                    state=dict(completed=len(rows),total=64,errors=sum('exception' in r for r in rows))
                    dump(out/'status.json',state);print(json.dumps(state),flush=True)
    summary=dict(frames=len(rows),baseline_hits=sum(r['judge']['top16_hit'] for r in baseline.values()),
        baseline_top1=sum(r['judge']['first_hit_rank']==1 for r in baseline.values()),
        errors=sum('exception' in r for r in rows),elapsed_s=time.perf_counter()-start,variants={})
    for name in NAMES:
        hits=top1=0;gains=[];losses=[]
        for r in rows:
            k=r['frame_key'];j=r.get('variants',{}).get(name,{}).get('judge',{})
            hit=j.get('top16_hit',False);hits+=hit;top1+=j.get('first_hit_rank')==1
            if hit and not baseline[k]['judge']['top16_hit']: gains.append(k)
            if not hit and baseline[k]['judge']['top16_hit']: losses.append(k)
        summary['variants'][name]=dict(hits=hits,top1=top1,gains=sorted(gains),losses=sorted(losses))
    dump(out/'summary.json',summary);dump(out/'status.json',dict(state='COMPLETE',**summary))
    print(json.dumps(summary),flush=True)
if __name__=='__main__': main()
