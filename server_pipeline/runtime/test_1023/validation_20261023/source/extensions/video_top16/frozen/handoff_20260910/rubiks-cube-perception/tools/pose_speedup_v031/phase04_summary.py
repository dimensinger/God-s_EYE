"""Aggregate frozen Phase 4 comparisons and verify saved timing outputs."""
import json
from pathlib import Path
import numpy as np
from .phase00 import RUN,digest
from .phase01 import write

ROOT=RUN/'phase04'


def read(path):return json.loads(path.read_text(encoding='utf-8'))


def signature(row):
    # The elapsed time is the only expected varying prediction field.
    prediction=dict(row['prediction'])
    prediction.pop('timings',None)
    return prediction


def summarize(name):
    folder=ROOT/name
    predictions=[read(folder/'predictions'/f'{i:04d}.json') for i in range(64)]
    quality=read(folder/'paired_quality.json')
    timing=read(folder/'timing12_pair/summary.json')
    rows=read(folder/'timing12_pair/measurements.json')
    comparison=[]
    for item in rows:
        path=Path(item['output_path'])
        if digest(path)!=item['output_digest']:
            raise RuntimeError(f'Timing output digest mismatch: {path}')
        frame=int(item['frame_key'].split(':')[-1])
        compared=read(path)
        baseline=predictions[frame] if item['variant']==name else read(
            RUN/'phase03/B3/predictions'/f'{frame:04d}.json')
        if signature(compared)!=signature(baseline):
            raise RuntimeError(f'{item["variant"]} timed output differs from judged output: {path}')
        comparison.append(path.name)
    details=[p['proposal_details'] for p in predictions]
    ms={key:dict(p50=float(np.percentile([d.get(key,0) for d in details],50)),
                 p95=float(np.percentile([d.get(key,0) for d in details],95)))
        for key in ('network_ms','total_proposal_ms')}
    used_groups={str(i):sum(any(f'C0_group{i}' in c['source_key'] for c in p['prediction']['candidates'])
        for p in predictions if p['prediction']) for i in range(4)}
    return dict(quality=quality,timing=timing,proposal_ms=ms,
                p3p_calls_distribution={str(i):sum(d.get('p3p_calls',0)==i for d in details) for i in range(5)},
                system_returned_roots_total=sum(sum(g.get('roots',0) for g in d.get('groups',[])) for d in details),
                legal_roots_after_cheap_check_total=sum(d.get('raw_roots',0) for d in details),
                proposal_duplicates_total=sum(d.get('duplicates',0) for d in details),
                candidate_source_group_frame_counts=used_groups,
                timed_outputs_matching_judged=len(comparison),
                timed_outputs_total=len(rows))


def main():
    report={name:summarize(name) for name in ('C0','C1')}
    output={name:{'top16':report[name]['quality'].get('variant_top16',report[name]['quality'].get('C0_top16')),
                  'top1':report[name]['quality'].get('variant_top1',report[name]['quality'].get('C0_top1'))}
            for name in ('C0','C1')}
    output['B3']={'top16':19,'top1':16}
    sets={name:{i for i in range(64) if read(folder/'judgments'/f'{i:04d}.json')['top16']}
          for name,folder in [('B3',RUN/'phase03/B3'),('C0',ROOT/'C0'),('C1',ROOT/'C1')]}
    report['comparison']=dict(strict_dev64=output,
                              offline_union_upper_bound_ignoring_four_start_budget={
                                  'B3_C0':len(sets['B3']|sets['C0']),
                                  'B3_C1':len(sets['B3']|sets['C1']),
                                  'all_three':len(set.union(*sets.values()))},
                              upper_bound_not_a_deployable_algorithm=True)
    write(ROOT/'summary.json',report)

if __name__=='__main__':main()
