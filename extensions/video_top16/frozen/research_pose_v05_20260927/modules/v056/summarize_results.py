"""Check completed v0.5.6 records and export compact, auditable tables."""
from __future__ import annotations

import csv
import json
from pathlib import Path

from tools.pose_speedup_v05.baseline import BASE, DATA, read_json, read_jsonl

HERE = Path(__file__).resolve().parent


def csv_write(path: Path, fields: list[str], rows: list[dict]):
    with path.open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main():
    obs = read_jsonl(DATA / 'observations.jsonl')
    quality = []
    iterations = []
    for idx in range(500):
        record = read_json(HERE / 'full500_v2_rows' / f'{idx:04d}.json')
        reference = read_json(BASE / 'pose/B' / f'{idx:04d}.json')
        assert record['frame_index'] == idx and record['variant'] == 'cache_v2'
        assert record['frame_key'] == obs[idx].get('frame_key') == reference['frame_key']
        assert record['reference_top16'] == bool(reference['judgment']['top16'])
        assert len(record['prediction']['candidates']) <= 16
        q = dict(frame_index=idx, frame_key=record['frame_key'],
                 reference_top16=int(record['reference_top16']),
                 batch_top16=int(record['new_top16']),
                 result=('retained' if record['reference_top16'] and record['new_top16']
                         else 'lost' if record['reference_top16']
                         else 'gained' if record['new_top16'] else 'still_failed'),
                 candidate_count=len(record['prediction']['candidates']),
                 adjustment_ms=record['solver_ms'])
        quality.append(q)
        stages = record['prediction']['stage_counts']
        iterations.append(dict(frame_index=idx,
                               coarse_matrix_steps=stages['coarse'].get('matrix_steps',0),
                               strict_matrix_steps=stages['strict'].get('matrix_steps',0),
                               coarse_accepted=stages['coarse'].get('accepted_steps',0),
                               strict_accepted=stages['strict'].get('accepted_steps',0),
                               coarse_rejected=stages['coarse'].get('rejected_steps',0),
                               strict_rejected=stages['strict'].get('rejected_steps',0),
                               boundary_fallbacks=sum(stages[s].get('boundary_fallbacks',0)
                                                      for s in ('coarse','strict')),
                               geometry_cache_hits=sum(stages[s].get('geometry_cache_hits',0)
                                                       for s in ('coarse','strict')),
                               geometry_cache_misses=sum(stages[s].get('geometry_cache_misses',0)
                                                         for s in ('coarse','strict'))))
    csv_write(HERE/'paired_results.csv', list(quality[0]), quality)
    csv_write(HERE/'iteration_trace.csv', list(iterations[0]), iterations)
    timing = []
    for filename, variant in (('paired20_rows','batch_first'),('paired20_v2_rows','batch_cached')):
        for path in sorted((HERE/filename).glob('*.json')):
            row = read_json(path)
            timing.append(dict(frame_index=row['frame_index'],variant=variant,
                               analytic_ms=row['analytic_ms'],batch_ms=row['batch_ms'],
                               difference_ms=row['batch_ms']-row['analytic_ms']))
    csv_write(HERE/'timing.csv',list(timing[0]),timing)
    expected=read_json(HERE/'full500_v2_summary.json')
    assert len(quality)==500
    assert sum(row['batch_top16'] for row in quality)==expected['batch_hits']==412
    assert sum(row['reference_top16'] for row in quality)==expected['reference_hits']==411
    assert sum(row['boundary_fallbacks'] for row in iterations)==expected['boundary_fallbacks']
    out=dict(frames=500,reference_hits=411,batch_hits=412,
             lost=[row['frame_index'] for row in quality if row['result']=='lost'],
             gained=[row['frame_index'] for row in quality if row['result']=='gained'],
             geometry_cache_hits=sum(row['geometry_cache_hits'] for row in iterations),
             geometry_cache_misses=sum(row['geometry_cache_misses'] for row in iterations),
             timing_rows=len(timing))
    (HERE/'audit_summary.json').write_text(json.dumps(out,indent=2),encoding='utf-8')
    print(json.dumps(out,indent=2))


if __name__=='__main__':
    main()
