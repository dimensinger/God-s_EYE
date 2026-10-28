"""Known-data S0 regression. Cached B0 is for accuracy, never speed claims."""
import os
for name in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[name] = '1'
import argparse
import hashlib
import json
import time
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed
from .common import ROOT, HISTORY, RUN, load, dump, status
from .result_journal import Journal, paired_stages


def signature(prediction):
    return [(c['candidate_id'], c['rank'], c['axis'], tuple(c['rvec']), tuple(c['tvec']),
             c['theta1_deg'], c['theta2_deg']) for c in prediction['candidates']]

def worker(task):
    scope, index, record, truth, cached, reference, cfg, out = task
    import cv2
    cv2.setNumThreads(1)
    from tools.pose_joint_error.run_p3_baseline import sub_observation
    from tools.top64_uniform_error.solver import solve_observation
    from tools.pose_mixed_joint.judge_cache import MemoJudge
    from tools.pose_mixed_joint.confirmation_shared_eval import audit
    from .stable_reference import solve_frame
    journal = Journal(Path(out)/'frames'/('%04d.jsonl' % index))
    started = time.perf_counter()
    def baseline():
        if cached is not None: return cached['prediction']
        assert len(record['observed_rois']) == 1
        sub = sub_observation(record, record['observed_rois'][0])
        return solve_observation(sub, cfg)
    def new(previous):
        callback = (lambda *_: previous) if previous is not None else None
        result = solve_frame(record, cfg, baseline_call=callback)
        result['frame_key'] = record['frame_key']
        return result
    memo = []
    def judge(prediction):
        for old in (cached, reference):
            if old is not None and 'exception' not in old and signature(prediction) == signature(old['prediction']):
                return old['judge']
        if not memo: memo.append(MemoJudge(truth))
        return memo[0](prediction)
    stages = paired_stages(journal, baseline, new, judge)
    p = stages.get('new_prediction', {})
    if p.get('state') == 'COMPLETE':
        sub = sub_observation(record, record['observed_rois'][0])
        journal.call('new_output_audit', lambda: audit(p['result'], sub))
    result = dict(scope=scope, frame_key=record['frame_key'], stages=journal.completed,
        cached_baseline=cached is not None, reference=reference['judge'],
        historical_exception='exception' in reference, elapsed_s=time.perf_counter()-started,
        note='Known-data regression, not independent confirmation or runtime benchmark')
    dump(Path(out)/'frames'/('%04d.json' % index), result)
    return result

def data_for(scope):
    if scope == 'development':
        data = Path(json.loads((HISTORY/'execution_inputs.json').read_text())['active_data'])
        base = {r['frame_key']:r for r in load(HISTORY/'p3/baseline_full500_v1/results.jsonl')}
        ref = {r['frame_key']:r for r in load(HISTORY/'p4/full500_balanced_order_v1/results.jsonl')}
    else:
        data = HISTORY/'p5/confirmation512_v1'
        records = load(HISTORY/'p5/paired_confirmation512_v1/results.jsonl')
        ref = {r['frame_key']:r for r in records}
        base = {r['frame_key']:dict(prediction=r['baseline_prediction'], judge=r['baseline_judge'])
                for r in records if 'exception' not in r}
    obs = load(data/'observations.jsonl')
    truth = {r['frame_key']:r for r in load(data/'hidden_gt.jsonl')}
    if scope == 'exceptions':
        obs = [o for o in obs if 'exception' in ref[o['frame_key']]]
    return obs, truth, base, ref

def verdict(row, name='new_judge'):
    event = row['stages'].get(name, {})
    return event.get('result', {}) if event.get('state') == 'COMPLETE' else {}

def summarize(rows):
    gains = [r['frame_key'] for r in rows if verdict(r).get('top16_hit',False) and not r['reference']['top16_hit']]
    losses = [r['frame_key'] for r in rows if r['reference']['top16_hit'] and not verdict(r).get('top16_hit',False)]
    return dict(completed=len(rows), hits=sum(verdict(r).get('top16_hit',False) for r in rows),
        top1=sum(verdict(r).get('first_hit_rank')==1 for r in rows), gains=gains, losses=losses,
        failed_stages=sum(e['state']=='FAILED' for r in rows for e in r['stages'].values()))

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--scope', choices=['exceptions','development','known512'], required=True)
    parser.add_argument('--workers', type=int, default=4)
    args = parser.parse_args()
    frozen = json.loads((HISTORY/'p5/frozen_balanced_solver.json').read_text())
    for name, digest in frozen['source_versions'].items():
        assert hashlib.sha256(Path(name).read_bytes()).hexdigest() == digest, name
    versions = {n:hashlib.sha256((ROOT/'tools/pose_speedup_v01'/n).read_bytes()).hexdigest()
                for n in ('surface_guard.py','stable_reference.py','result_journal.py')}
    out = RUN/'s0'/('regression_'+args.scope+'_v1')
    out.mkdir(parents=True, exist_ok=True)
    if (out/'source_manifest.json').exists():
        assert json.loads((out/'source_manifest.json').read_text()) == versions
    else: dump(out/'source_manifest.json', versions)
    obs, truth, base, ref = data_for(args.scope)
    rows = []; tasks = []
    for i, record in enumerate(obs):
        path = out/'frames'/('%04d.json' % i)
        if path.exists(): rows.append(json.loads(path.read_text(encoding='utf-8')))
        else:
            k = record['frame_key']
            tasks.append((args.scope,i,record,truth[k],base.get(k),ref[k],frozen['legacy_config'],str(out)))
    status('S0','REGRESSION_RUNNING',scope=args.scope,completed=len(rows),total=len(obs),
           historical_files_unchanged=True, no_speed_claim=True)
    started = time.perf_counter()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for future in as_completed([pool.submit(worker,t) for t in tasks]):
            rows.append(future.result())
            progress = summarize(rows)
            dump(out/'status.json', dict(state='RUNNING', total=len(obs), **progress))
            if len(rows)%32 == 0: print(json.dumps(progress), flush=True)
    rows.sort(key=lambda r:r['frame_key'])
    with (out/'results.jsonl').open('w',encoding='utf-8') as handle:
        for row in rows: handle.write(json.dumps(row,allow_nan=False)+'\n')
    summary = summarize(rows)
    summary.update(scope=args.scope, total=len(obs), elapsed_s=time.perf_counter()-started,
        reference_hits=sum(r['reference']['top16_hit'] for r in rows),
        reference_top1=sum(r['reference']['first_hit_rank']==1 for r in rows),
        repaired_exception_frames=[r['frame_key'] for r in rows if r['historical_exception'] and
            r['stages'].get('new_prediction',{}).get('state')=='COMPLETE'],
        rejected_occurrences=sum(r['stages'].get('new_prediction',{}).get('result',{}).
            get('surface_audit',{}).get('rejected_occurrences',0) for r in rows),
        cached_baseline_for_accuracy_only=True, historical_results_unchanged=True)
    summary['passed'] = (len(rows)==len(obs) and not summary['failed_stages'] and
        not summary['losses'] and summary['top1']>=summary['reference_top1'])
    dump(out/'summary.json', summary)
    dump(out/'status.json', dict(state='COMPLETE',**summary))
    status('S0','REGRESSION_COMPLETE',scope=args.scope,summary=summary)
    print(json.dumps(summary),flush=True)
if __name__ == '__main__': main()
