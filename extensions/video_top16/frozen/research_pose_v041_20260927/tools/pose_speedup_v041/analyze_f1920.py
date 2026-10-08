"""Read-only-to-input diagnostics for fixed-camera runs."""
import argparse,csv,json
from pathlib import Path
import numpy as np
from .common import WORK,read,write

BASE=WORK/'artifacts/pose_speedup_v041/20260927_f1920_pipeline'
DATA=WORK/'inputs/size_trial500_d5_20_57mm_f1920'
def main():
    parser=argparse.ArgumentParser();parser.add_argument('run');args=parser.parse_args()
    folder=BASE/args.run
    truths=[json.loads(x) for x in (DATA/'hidden_gt.jsonl').read_text().splitlines()]
    lineage=[json.loads(x) for x in (DATA/'error_lineage.jsonl').read_text().splitlines()]
    observations=[json.loads(x) for x in (DATA/'observations.jsonl').read_text().splitlines()]
    report={}
    for mode in ('A','A_proj','B'):
        rows=[]
        for path in sorted((folder/mode).glob('*.json')):
            r=read(path);i=r['frame_index'];s=truths[i]['scene'];o=observations[i];e=lineage[i]['kinds']
            start=r['prediction'].get('start_reports',[]);judged=r['judgment'].get('candidate_judgments',[])
            counts=[p.get('initial_support',0) for p in start]
            initials=[p['initial'] for p in start if 'initial' in p];finals=[p['score'] for p in start if 'score' in p]
            before=[p['initial_mean_error_px'] for p in start if p.get('initial_mean_error_px') is not None]
            after=[p['final_mean_error_px'] for p in start if p.get('final_mean_error_px') is not None]
            hit=bool(r['judgment']['top16']);has_bbox=any(c['bbox_pass'] for c in judged)
            rows.append(dict(index=i,hit=hit,distance=float(np.linalg.norm(s['tvec_gt'])/3),bbox_short=min(s['cube_bbox'][2:]),
                points=len(o['vertices_xy'])+len(o['centers_xy']),missing=sum(len(e[k]['missing_indices']) for k in e),
                extra=sum(len(e[k]['extras']) for k in e),position_over5=sum(p['distance_px']>5 for k in e for p in e[k]['matched']),
                start_count=len(start),zero_initial_support=sum(v==0 for v in counts),max_initial_support=max(counts,default=0),
                initial_cost_median=float(np.median(initials)) if initials else None,
                final_cost_median=float(np.median(finals)) if finals else None,
                initial_matched_error_px_median=float(np.median(before)) if before else None,
                final_matched_error_px_median=float(np.median(after)) if after else None,
                reason='PASS' if hit else ('NO_CANDIDATES' if not judged else ('COVERAGE' if has_bbox else 'BBOX')),
                candidate_count=len(judged),pose_ms_parallel_diagnostic=r['pose_ms_parallel_diagnostic']))
            rows[-1]['output_parent_count']=len({c.get('parent_index') for c in r['prediction']['candidates']})
            coarse=[p for p in start if p.get('coarse')]
            rows[-1]['coarse_rescued_zero_starts']=sum(p.get('initial_support',0)==0 and p['coarse'].get('strict_support_after_coarse',0)>0 for p in coarse)
            rows[-1]['coarse_lost_supported_starts']=sum(p.get('initial_support',0)>0 and p['coarse'].get('strict_support_after_coarse',0)==0 for p in coarse)
            rows[-1]['max_strict_support_after_coarse']=max((p['coarse'].get('strict_support_after_coarse',0) for p in coarse),default=0)
        if not rows:continue
        def summary(values):
            return dict(n=len(values),hits=sum(r['hit'] for r in values),
                failures_by_reason={key:sum(r['reason']==key for r in values) for key in ('BBOX','COVERAGE','NO_CANDIDATES')},
                mean_zero_initial_support=float(np.mean([r['zero_initial_support'] for r in values])) if values else None,
                mean_max_initial_support=float(np.mean([r['max_initial_support'] for r in values])) if values else None,
                mean_output_parent_count=float(np.mean([r['output_parent_count'] for r in values])) if values else None,
                failures=[r['index'] for r in values if not r['hit']])
        groups={'5-10':lambda r:r['distance']<10,'10-20':lambda r:r['distance']>=10,
            'short<220':lambda r:r['bbox_short']<220,'short220-400':lambda r:220<=r['bbox_short']<400,'short>=400':lambda r:r['bbox_short']>=400,
            'points<=3':lambda r:r['points']<=3,'points4-6':lambda r:4<=r['points']<=6,'points>=7':lambda r:r['points']>=7,
            'missing':lambda r:r['missing']>0,'extra':lambda r:r['extra']>0,'no_missing_extra':lambda r:r['missing']==r['extra']==0,
            'position_over5':lambda r:r['position_over5']>0,'failed_only':lambda r:not r['hit']}
        report[mode]=dict(overall=summary(rows),groups={k:summary([r for r in rows if predicate(r)]) for k,predicate in groups.items()})
        with (folder/f'{mode}_diagnostics.csv').open('w',newline='',encoding='utf-8') as f:
            writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    write(folder/'diagnostics.json',report)
    print(json.dumps({m:v['overall'] for m,v in report.items()},indent=2))

if __name__=='__main__':main()
