"""Phase 5 bounded-input and same-output time/quality accounting."""
import json
from pathlib import Path
import numpy as np
from .phase00 import RUN,digest
from .phase01 import write
from .phase04_summary import signature

OUT=RUN/'phase05'
ROOT=RUN/'phase04'


def read(path):return json.loads(path.read_text(encoding='utf-8'))


def time_quality():
    measures=read(ROOT/'C1/timing12_pair/measurements.json')
    output={}
    for name,folder in (('B3',RUN/'phase03/B3'),('C1',ROOT/'C1')):
        rows=[r for r in measures if r['variant']==name]
        if len(rows)!=36:raise RuntimeError('Expected three rounds on 12 fixed frames')
        joined=[]
        for r in rows:
            idx=int(r['frame_key'].split(':')[-1])
            judgment=read(folder/'judgments'/f'{idx:04d}.json')
            output_path=Path(r['output_path'])
            if digest(output_path)!=r['output_digest']:
                raise RuntimeError(f'Timing output content changed: {output_path}')
            timed=read(output_path)
            judged=read(folder/'predictions'/f'{idx:04d}.json')
            if signature(timed)!=signature(judged):
                raise RuntimeError(f'Timed output differs from judged output: {output_path}')
            actual=timed['prediction']
            if judgment['frame_key']!=r['frame_key']:
                raise RuntimeError('Timing/quality frame mismatch')
            joined.append(dict(frame_key=r['frame_key'],repeat=r['repeat'],
                elapsed_ms=r['elapsed_ms'],strict_top16=bool(judgment['top16']),
                strict_top1=bool(judgment['top1']),
                timely_top16=bool(judgment['top16'] and r['elapsed_ms']<=100),
                timely_top1=bool(judgment['top1'] and r['elapsed_ms']<=100),
                candidates=len(actual['candidates']),work_counts=actual.get('work_counts',{})))
        elapsed=np.asarray([r['elapsed_ms'] for r in joined])
        output[name]=dict(calls=36,distinct_frames=12,
            exact_outputs_matching_judged=len(joined),
            strict_top16_calls=sum(r['strict_top16'] for r in joined),
            H16_pose_100ms_calls=sum(r['timely_top16'] for r in joined),
            strict_top1_calls=sum(r['strict_top1'] for r in joined),
            H1_pose_100ms_calls=sum(r['timely_top1'] for r in joined),
            over_100ms=int((elapsed>100).sum()),
            p50_ms=float(np.percentile(elapsed,50)),p95_ms=float(np.percentile(elapsed,95)),
            p99_ms=float(np.percentile(elapsed,99)),max_ms=float(elapsed.max()),
            candidate_count_mean=float(np.mean([r['candidates'] for r in joined])),
            refinement_starts_max=max(r['work_counts'].get('refined_starts',0) for r in joined),
            refinement_evaluations_total=sum(r['work_counts'].get('refinement_evaluations',0) for r in joined),
            rows=joined)
    write(OUT/'time_bound_quality.json',dict(scope='12 fixed dev frames x 3 repeats, pose only, same saved outputs and judgments',
          baseline='B3',candidate='C1',variants=output,
          repeated_calls_not_independent_frames=True,holdout192_read=False))


def stress():
    record=read(OUT/'stress_results.json')
    rows=record['rows']
    summary={name:dict(cases=len([r for r in rows if r['variant']==name]),
                       exceptions=[r['case'] for r in rows if r['variant']==name and r['error']],
                       statuses={r['case']:r['status'] for r in rows if r['variant']==name},
                       empty_input_candidates=next(r['candidates'] for r in rows if r['variant']==name and r['case']=='empty_points'),
                       two_roi_status=next(r['status'] for r in rows if r['variant']==name and r['case']=='two_rois'))
             for name in ('B3','C1')}
    write(OUT/'stress_summary.json',dict(summary=summary,
          quality_judgment='not applicable to constructed modifications',
          source_frame='fixed first development observation',holdout192_read=False))


def application_assets():
    inventory=read(RUN.parent.parent/'pose_speedup_v03/20260925_run001/phase00/vision_inventory.json')
    videos=[dict(path=row['path'],available=Path(row['path']).is_file()) for row in inventory['videos']]
    models=[dict(path=row['path'],available=Path(row['path']).is_file()) for row in inventory['models']]
    repo=RUN.parent.parent.parent
    alternative_models=[
        dict(name='later YOLO-m point model, OpenVINO FP32',
             paths=[str(repo.parent.parent/'artifacts/yolom_reverse_ablation_20260920/neck_mild_train'/f'epoch1.paired_fp32.{ext}') for ext in ('xml','bin')]),
        dict(name='locator A192-v2, OpenVINO FP32',
             paths=[str(repo/'artifacts/locator_a192_v2/exports/l192_full_fp32_run002'/f'locator_fp32.{ext}') for ext in ('xml','bin')]),
    ]
    for item in alternative_models:
        item['all_files_available']=all(Path(path).is_file() for path in item['paths'])
        item['runtime_compatibility_checked']=False
    onnx=repo/'artifacts/locator_a192_v2/exports/l192_full_fp32_run002/locator.onnx'
    report=dict(videos=videos,models=models,
        available_videos=sum(x['available'] for x in videos),
        available_models=sum(x['available'] for x in models),
        alternative_models=alternative_models,
        locator_onnx=dict(path=str(onnx),available=onnx.is_file()),
        recorded_20260925_inventory_not_current=not(all(x['available'] for x in videos+models)),
        T_app_measured=False,
        reason='The 5 archived videos and 5 archived models are absent at recorded paths. No local video was found. Two later OpenVINO model pairs exist, but compatibility and runtime were not checked; they do not by themselves restore an RGB application input.',
        implication='No end-to-end RGB timing or real-image pose accuracy claim is possible in this run.')
    write(OUT/'application_asset_status.json',report)


def main():
    time_quality();stress();application_assets()
    write(OUT/'holdout_access.json',dict(holdout192_opened=False,
          reason='No single variant passed the quality continuation condition on independent tune256 and known dev64; do not consume sealed holdout for selection.'))

if __name__=='__main__':main()
