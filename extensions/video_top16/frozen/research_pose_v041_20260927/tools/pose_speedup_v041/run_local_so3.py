"""Paired local-SO3 experiment: replay saved B starts, never select with GT."""
import argparse,time
from concurrent.futures import ProcessPoolExecutor,as_completed
import numpy as np
from .common import WORK,read,write
from .full500 import BASE,DATA,OUT,judge_until_hit
from .run_distance_ab100 import jsonl,sample_indices
from .refine import solve_starts
from .local_so3 import choose,roi_short_side

ROOT=BASE/'local_so3'
CFG=WORK/'configs/pose_speedup_v041/f1920_coarse.json'
ROI_THRESHOLD=550.


def one(task):
    index,observation,truth=task
    path=ROOT/'frames'/f'{index:04d}.json'
    if path.exists():
        row=read(path)
        assert row['frame_key']==observation['frame_key']
        return row
    baseline=read(OUT/'B'/f'{index:04d}.json')
    assert baseline['frame_key']==observation['frame_key'] and len(baseline['starts'])==16
    roi=roi_short_side(observation);enabled=roi>=ROI_THRESHOLD
    if enabled:
        began=time.perf_counter()
        starts,branch=choose(observation,baseline['starts'],read(CFG))
        prediction=solve_starts(observation,starts,read(CFG))
        judge=judge_until_hit(prediction,truth)
        elapsed=(time.perf_counter()-began)*1000
    else:
        starts=[np.asarray(q,float) for q in baseline['starts']]
        branch=[];prediction=baseline['prediction'];judge=baseline['judgment'];elapsed=0.
    row=dict(frame_index=index,frame_key=observation['frame_key'],roi_short_px=roi,
             local_enabled=enabled,baseline_top16=baseline['judgment']['top16'],
             prediction=prediction,judgment=judge,original_starts=baseline['starts'],
             selected_starts=[q.tolist() for q in starts],branches=branch,
             local_and_refine_ms_parallel_diagnostic=elapsed)
    write(path,row)
    return row


def ids_for(subset,truth):
    if subset=='fixed100':return sample_indices()
    if subset=='gt_large':return [i for i,g in enumerate(truth) if min(g['scene']['cube_bbox'][2:])>=400]
    return list(range(500))


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--subset',choices=('fixed100','gt_large','full500'),required=True)
    parser.add_argument('--workers',type=int,default=4)
    args=parser.parse_args()
    assert args.workers>=1 and read(CFG)['coarse']['enabled']
    obs=jsonl(DATA/'observations.jsonl');truth=jsonl(DATA/'hidden_gt.jsonl')
    assert len(obs)==len(truth)==500 and len(list((OUT/'B').glob('*.json')))==500
    ids=ids_for(args.subset,truth)
    manifest=dict(source=str(OUT/'B'),dataset=str(DATA),configuration=read(CFG),
                  branch_degrees=[5.,10.],branch_axes='camera x/y/z, positive and negative',
                  observed_roi_short_threshold_px=ROI_THRESHOLD,
                  selection='one lowest observation-only wide cost per saved B start, original included',
                  refinement='same existing coarse and strict stages',judge='same final judge')
    if (ROOT/'manifest.json').exists():assert read(ROOT/'manifest.json')==manifest
    write(ROOT/'manifest.json',manifest)
    tasks=[(i,obs[i],truth[i]) for i in ids]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        pending=[pool.submit(one,task) for task in tasks]
        for n,future in enumerate(as_completed(pending),1):
            future.result()
            if n%10==0 or n==len(ids):print(args.subset,n,len(ids),flush=True)
    rows=[read(ROOT/'frames'/f'{i:04d}.json') for i in ids]
    summary=dict(subset=args.subset,n=len(ids),enabled=sum(r['local_enabled'] for r in rows),
                 baseline_hits=sum(r['baseline_top16'] for r in rows),
                 local_hits=sum(r['judgment']['top16'] for r in rows),
                 gained=[r['frame_index'] for r in rows if r['judgment']['top16'] and not r['baseline_top16']],
                 lost=[r['frame_index'] for r in rows if r['baseline_top16'] and not r['judgment']['top16']],
                 changed_start_frames=sum(any(np.linalg.norm(np.asarray(a)-np.asarray(b))>1e-10
                     for a,b in zip(r['original_starts'],r['selected_starts'])) for r in rows))
    write(ROOT/f'{args.subset}_summary.json',summary)
    print(summary,flush=True)


if __name__=='__main__':main()
