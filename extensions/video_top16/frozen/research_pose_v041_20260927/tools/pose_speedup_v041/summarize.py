"""Paired 500-frame results under the unchanged v0.4.1 distance contract."""
import json
import numpy as np
from .common import RUN,WORK,write,status

def records(relative):
    path=RUN/relative
    files=[path/f'{i:04d}.json' for i in range(500)]
    missing=[i for i,p in enumerate(files) if not p.exists()]
    assert not missing,(relative,missing[:20],len(missing))
    rows=[json.loads(p.read_text(encoding='utf-8')) for p in files]
    assert [r['frame_index'] for r in rows]==list(range(500))
    return rows

def stats(rows,indices):
    selected=[rows[i] for i in indices];times=np.array([x['pose_ms_parallel_diagnostic'] for x in selected])
    return dict(frames=len(selected),top1=sum(x['judgment']['top1'] for x in selected),top16=sum(x['judgment']['top16'] for x in selected),
        empty=sum(not x['prediction']['candidates'] for x in selected),
        no_observations=sum(x['prediction']['status']=='NO_OBSERVATIONS' for x in selected),
        all_starts_unmatched=sum(bool(x['prediction'].get('start_reports')) and
            all(s.get('reason')=='ALL_UNMATCHED' for s in x['prediction']['start_reports']) for x in selected),
        invalid_parent_count=sum(s.get('reason')=='INVALID_PARENT' for x in selected for s in x['prediction'].get('start_reports',[])),
        actual_start_mean=float(np.mean([x['prediction'].get('work_counts',{}).get('actual_start_slots',0) for x in selected])) if selected else None,
        returned_mean=float(np.mean([len(x['prediction']['candidates']) for x in selected])) if selected else None,
        pose_ms_parallel_diagnostic={'p50':float(np.percentile(times,50)),'p95':float(np.percentile(times,95))} if len(times) else None)

def main():
    a=records('P3/A_gt_near16_full');b=records('P4/B_observation_only')
    gt=[json.loads(x) for x in (WORK/'inputs/standard500/hidden_gt.jsonl').read_text(encoding='utf-8').splitlines()]
    obs=[json.loads(x) for x in (WORK/'inputs/standard500/observations.jsonl').read_text(encoding='utf-8').splitlines()]
    lineage=[json.loads(x) for x in (WORK/'inputs/standard500/error_lineage.jsonl').read_text(encoding='utf-8').splitlines()]
    assert len(gt)==len(obs)==len(lineage)==500
    assert all(a[i]['frame_key']==b[i]['frame_key']==gt[i]['frame_key']==obs[i]['frame_key'] for i in range(500))
    delta=np.array([np.linalg.norm(g['scene']['tvec_gt'])/3 for g in gt]);inside=np.flatnonzero((delta>=5)&(delta<=40)).tolist();outside=np.flatnonzero((delta<5)|(delta>40)).tolist()
    paired=dict(both=sum(a[i]['judgment']['top16'] and b[i]['judgment']['top16'] for i in range(500)),
        A_only=sum(a[i]['judgment']['top16'] and not b[i]['judgment']['top16'] for i in range(500)),
        B_only=sum(b[i]['judgment']['top16'] and not a[i]['judgment']['top16'] for i in range(500)),
        neither=sum(not a[i]['judgment']['top16'] and not b[i]['judgment']['top16'] for i in range(500)))
    missing=[];extra=[]
    for row in lineage:
        kinds=row['kinds']
        missing.append(any(kinds[k]['missing_indices'] or any(x['distance_px']>5 for x in kinds[k]['matched']) for k in ('center','vertex')))
        extra.append(any(kinds[k]['extras'] or any(x['distance_px']>5 for x in kinds[k]['matched']) for k in ('center','vertex')))
    groups={'no_missing_or_extra':[i for i in range(500) if not missing[i] and not extra[i]],
            'at_least_one_missing':[i for i in range(500) if missing[i]],
            'at_least_one_extra':[i for i in range(500) if extra[i]],
            'both_missing_and_extra':[i for i in range(500) if missing[i] and extra[i]]}
    report=dict(version='0.4.1',dataset='original reused real3059_joint500 development set',distance_domain=[5,40],
        domain=dict(below5=int((delta<5).sum()),inside=len(inside),above40=int((delta>40).sum()),within_indices=inside),
        full500={'A':stats(a,range(500)),'B':stats(b,range(500))},inside_domain={'A':stats(a,inside),'B':stats(b,inside)},
        outside_domain={'A':stats(a,outside),'B':stats(b,outside)},paired_top16=paired,
        error_groups_5px={name:{'A':stats(a,indices),'B':stats(b,indices)} for name,indices in groups.items()},one_center=True,
        warning='483 GT geometries fall below the configured distance minimum. Full500 is mostly out of domain.',
        timing_note='Parallel offline diagnostic includes selection, refinement and output checks, excludes GT judge and file writes; not serial T_pose. A uses GT to select starts.')
    write(RUN/'P5/summary.json',report)
    status('P5','SUMMARY_COMPLETE',full500_A=report['full500']['A']['top16'],full500_B=report['full500']['B']['top16'],inside_A=report['inside_domain']['A']['top16'],inside_B=report['inside_domain']['B']['top16'],inside_count=len(inside))
    print('SUMMARY_COMPLETE',report['full500']['A']['top16'],report['full500']['B']['top16'],flush=True)
if __name__=='__main__':main()
