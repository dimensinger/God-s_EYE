"""Paired fresh-data confirmation; no algorithm changes and no timing claims."""
import os
for key in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[key] = '1'
import argparse
import json
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from .final_confirmation_common import OUT, DATA, RESULTS, FREEZE, COUNT, load, dump, digest, verify, read_json
from tools.pose_speedup_v01.result_journal import Journal
from tools.pose_speedup_v01.regression import signature
from tools.pose_speedup_v01.pipeline_variants import invoke
from .run_visibility_prepared import predict, NAME
from .coverage_tolerance import compare


def worker(task):
    index, observation, truth, config = task
    import cv2
    cv2.setNumThreads(1)
    from tools.pose_mixed_joint.confirmation_shared_eval import audit
    from tools.pose_mixed_joint.judge_cache import MemoJudge
    from tools.pose_speedup_v01.surface_guard import SurfaceGuard
    from tools.pose_joint_error.run_p3_baseline import sub_observation
    journal = Journal(RESULTS / 'frames' / ('%04d.jsonl' % index))
    calls = {'reference': lambda: invoke(observation, config, 'R_work'),
             'new': lambda: predict(observation, config)}
    order = ('reference', 'new') if index % 2 == 0 else ('new', 'reference')
    for name in order:
        journal.call(name + '_inference', calls[name])
    sub = sub_observation(observation, observation['observed_rois'][0])
    def check(prediction):
        result = audit(prediction, sub)
        guard = SurfaceGuard()
        if len(guard.filter(prediction['candidates'], 'independent_final')) != len(prediction['candidates']):
            raise RuntimeError('Invalid complete surface')
        return dict(result, complete_surface_pass=True)
    for name in ('reference', 'new'):
        event = journal.completed[name + '_inference']
        if event['state'] == 'COMPLETE':
            prediction = event['result']['prediction']
            journal.call(name + '_audit', lambda p=prediction: check(p))
    # Ground truth is first used after both full predictions and output checks.
    judge = None
    def judge_prediction(prediction):
        nonlocal judge
        if judge is None:
            judge = MemoJudge(truth)
        return judge(prediction)
    for name in ('reference', 'new'):
        event = journal.completed[name + '_inference']
        if event['state'] == 'COMPLETE':
            prediction = event['result']['prediction']
            journal.call(name + '_judge', lambda p=prediction: judge_prediction(p))
    stages = journal.completed
    row = dict(frame_key=observation['frame_key'], index=index, stages=stages,
               variant=NAME, fixed_reference='R_work', latency_claim=False)
    complete = all(stages.get(n + '_' + s, {}).get('state') == 'COMPLETE'
                   for n in ('reference', 'new') for s in ('inference', 'audit', 'judge'))
    reference = stages.get('reference_judge', {}).get('result', {})
    current = stages.get('new_judge', {}).get('result', {})
    row['top16'] = compare(reference, current, execution_ok=complete)
    row['top1'] = compare(reference, current, top1=True, execution_ok=complete)
    row['complete'] = complete
    row['ordered_candidates_identical'] = complete and signature(
        stages['reference_inference']['result']['prediction']) == signature(
        stages['new_inference']['result']['prediction'])
    dump(RESULTS / 'frames' / ('%04d.json' % index), row)
    return row


def summarize(rows):
    from collections import Counter
    result = dict(completed=len(rows), total=COUNT, latency_claim=False)
    for name in ('reference', 'new'):
        verdicts = [r.get('stages', {}).get(name + '_judge', {}).get('result', {}) for r in rows]
        result[name + '_top16'] = sum(bool(v.get('top16_hit')) for v in verdicts)
        result[name + '_top1'] = sum(v.get('first_hit_rank') == 1 for v in verdicts)
    result['incomplete_frames'] = [r['frame_key'] for r in rows if not r.get('complete')]
    result['nonidentical_frames'] = [r['frame_key'] for r in rows if not r.get('ordered_candidates_identical')]
    result['coverage'] = {k:dict(Counter(r.get(k, {}).get('reason', 'MISSING') for r in rows)) for k in ('top16', 'top1')}
    result['unacceptable'] = {k:[r['frame_key'] for r in rows if r.get(k, {}).get('acceptable') is False] for k in ('top16', 'top1')}
    result['unresolved'] = {k:[r['frame_key'] for r in rows if r.get(k, {}).get('acceptable') is None] for k in ('top16', 'top1')}
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--workers', type=int, choices=(1, 2, 4, 6), default=6)
    args = parser.parse_args()
    frozen = read_json(FREEZE); verify(frozen['source_versions']); verify(frozen['empirical_inputs'])
    audit = read_json(DATA / 'input_audit.json')
    if not audit['passed']:
        raise RuntimeError('New dataset audit has not passed')
    verify(audit['data_versions'])
    observations = load(DATA / 'observations.jsonl')
    truth = {r['frame_key']:r for r in load(DATA / 'hidden_gt.jsonl')}
    expected = [r['frame_key'] for r in observations]
    if len(expected) != COUNT or len(set(expected)) != COUNT or set(expected) != set(truth):
        raise RuntimeError('Invalid confirmation identities')
    config = dict(freeze_digest=digest(FREEZE), data_versions=audit['data_versions'],
                  frames=expected, workers=args.workers, independent_confirmation=True,
                  latency_claim=False, reference='R_work', variant=NAME)
    if (RESULTS / 'config.json').exists():
        if read_json(RESULTS / 'config.json') != config:
            raise RuntimeError('Resume differs from registered confirmation')
    else:
        dump(RESULTS / 'config.json', config)
    rows = []; tasks = []
    for index, observation in enumerate(observations):
        path = RESULTS / 'frames' / ('%04d.json' % index)
        if path.exists():
            row = read_json(path)
            if row['frame_key'] != expected[index]:
                raise RuntimeError('Stored frame identity differs')
            rows.append(row)
        else:
            tasks.append((index, observation, truth[expected[index]], frozen['legacy_config']))
    dump(RESULTS / 'status.json', dict(state='RUNNING', **summarize(rows)))
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(worker, task):task for task in tasks}
        for future in as_completed(futures):
            task = futures[future]
            try:
                row = future.result()
            except Exception:
                row = dict(frame_key=task[1]['frame_key'], index=task[0], complete=False,
                           exception=traceback.format_exc(), stages={}, latency_claim=False)
                dump(RESULTS / 'frames' / ('%04d.json' % task[0]), row)
            rows.append(row)
            progress = dict(state='RUNNING', **summarize(rows))
            dump(RESULTS / 'status.json', progress)
            if len(rows) % 16 == 0:
                print(json.dumps(progress), flush=True)
    rows.sort(key=lambda r:r['index'])
    with (RESULTS / 'results.jsonl').open('w', encoding='utf-8') as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + '\n')
    verify(frozen['source_versions']); verify(frozen['empirical_inputs']); verify(audit['data_versions'])
    summary = summarize(rows)
    summary.update(sources_unchanged=True, input_unchanged=True, default_replaced=False,
                   independent_confirmation_done=len(rows) == COUNT,
                   strict_absolute_pass=len(rows) == COUNT and summary['new_top16'] >= 385)
    summary['comparable_subset_pass'] = len(rows) == COUNT and not summary['incomplete_frames'] and all(
        not values for values in summary['unacceptable'].values())
    summary['complete_coverage_comparison'] = all(not values for values in summary['unresolved'].values())
    summary['output_audit_complete'] = len(rows) == COUNT and not summary['incomplete_frames']
    dump(RESULTS / 'summary.json', summary)
    dump(RESULTS / 'status.json', dict(state='COMPLETE', **summary))
    print(json.dumps(summary), flush=True)


if __name__ == '__main__':
    main()
