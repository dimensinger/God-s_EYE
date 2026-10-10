"""Finite pilot comparison: generation, rescoring and uncertainty separated."""
import os
for name in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'): os.environ[name]='1'
import argparse,json,time,traceback
from concurrent.futures import ProcessPoolExecutor,as_completed
import numpy as np
from .common import ROOT,RUN,load,dump,csv_rows
from .generation_pool import generate_pool
from .portfolio import unique,legacy_key,robust_rank,spread,weak_proposals

VARIANTS=('M','R5','R8','R12','U_select','U_proposals')

def predictions(record,baseline):
    from tools.pose_joint_error.run_p3_baseline import sub_observation
    assert len(record['observed_rois'])==1,'Pilot is explicitly single-ROI only'
    sub=sub_observation(record,record['observed_rois'][0])
    blocked=len(sub['vertices_xy'])<4 or not len(sub['centers_xy'])
    generated=generate_pool(sub,full_limit=96) if blocked else dict(candidates=[],checked_pool=[],work_counts={})
    base=generated['candidates'] or baseline['prediction']['candidates']
    pool=unique(base+sorted(generated['checked_pool'],key=legacy_key))
    total=generated['work_counts'].get('full_checks',0);out={}
    out['M']=dict(candidates=base,full_checks=total)
    # Fixed-pose ranking test; no claim of new robust pose optimization.
    for tau in (5.,8.,12.):
        ranked,n=robust_rank(pool[:32],sub,tau)
        out['R'+str(int(tau))]=dict(candidates=ranked,full_checks=total+n)
    out['U_select']=dict(candidates=spread(pool,np.asarray(sub['K']),protected=base),full_checks=total)
    children,work=weak_proposals(base,sub,24)
    out['U_proposals']=dict(candidates=spread(pool+children,np.asarray(sub['K']),protected=base),full_checks=total+work['full_checks'])
    for result in out.values():
        assert result['full_checks']<=128
        assert len(result['candidates'])<=16
        result['candidates']=[{**c,'rank':i+1} for i,c in enumerate(result['candidates'])]
    return out,dict(blocked=bool(blocked),generated=generated,uncertainty=work)

def worker(task):
    record,truth,baseline=task
    from tools.pose_joint_error.run_visibility_validation import judge
    start=time.perf_counter();values,diagnostics=predictions(record,baseline)
    for name,value in values.items():
        pred=dict(frame_key=record['frame_key'],candidates=value['candidates'])
        ids=[c['candidate_id'] for c in pred['candidates']]
        old_ids=[c['candidate_id'] for c in baseline['prediction']['candidates']]
        value['judge']=baseline['judge'] if ids==old_ids else judge(truth,pred)
    return dict(frame_key=record['frame_key'],variants=values,diagnostics=diagnostics,
                elapsed_s=time.perf_counter()-start)

def main():
    p=argparse.ArgumentParser();p.add_argument('--workers',type=int,default=2);args=p.parse_args()
    testdirs=sorted((RUN/'independent_geometry_tests').glob('run*/summary.json'))
    assert json.loads(testdirs[-1].read_text())['passed']
    out=RUN/'p4/finite64_v1';out.mkdir(parents=True,exist_ok=False)
    cfg=dict(variants=VARIANTS,generation_full_checks=96,per_variant_full_checks=128,
        robust_scope='fixed pose pool prefix <=32; no robust refinement',
        data='p1/A11',baseline='p1/baseline',default_unchanged=True)
    dump(out/'config.json',cfg)
    obs=load(RUN/'p1/A11/observations.jsonl');gt={r['frame_key']:r for r in load(RUN/'p1/A11/hidden_gt.jsonl')}
    base={r['frame_key']:r for r in load(RUN/'p1/baseline/results.jsonl') if r['condition']=='A11'}
    rows=[];start=time.perf_counter()
    with (out/'results.jsonl').open('w',encoding='utf-8') as f:
        with ProcessPoolExecutor(max_workers=args.workers) as executor:
            futures={executor.submit(worker,(o,gt[o['frame_key']],base[o['frame_key']])):o['frame_key'] for o in obs}
            for future in as_completed(futures):
                try: row=future.result()
                except Exception: row=dict(frame_key=futures[future],exception=traceback.format_exc())
                rows.append(row);f.write(json.dumps(row,allow_nan=False)+'\n');f.flush()
                if len(rows)%8==0:
                    progress=dict(completed=len(rows),total=64,errors=sum('exception' in r for r in rows))
                    dump(out/'status.json',progress);print(json.dumps(progress),flush=True)
    summary=dict(frames=len(rows),baseline_hits=sum(r['judge']['top16_hit'] for r in base.values()),
        baseline_top1=sum(r['judge']['first_hit_rank']==1 for r in base.values()),
        errors=sum('exception' in r for r in rows),elapsed_s=time.perf_counter()-start,variants={})
    for name in VARIANTS:
        gains=[];losses=[];hits=top1=0
        for row in rows:
            k=row['frame_key'];judge=row.get('variants',{}).get(name,{}).get('judge',{})
            hit=judge.get('top16_hit',False);hits+=hit;top1+=judge.get('first_hit_rank')==1
            if hit and not base[k]['judge']['top16_hit']: gains.append(k)
            if not hit and base[k]['judge']['top16_hit']: losses.append(k)
        summary['variants'][name]=dict(hits=hits,top1=top1,gains=sorted(gains),losses=sorted(losses))
    dump(out/'summary.json',summary);dump(out/'status.json',dict(state='COMPLETE',**summary))
    print(json.dumps(summary),flush=True)
if __name__=='__main__': main()
