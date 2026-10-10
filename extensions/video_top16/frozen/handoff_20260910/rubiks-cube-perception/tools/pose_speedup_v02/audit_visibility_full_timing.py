"""Audit all full-population timed outputs after the clean timer finishes."""
import os
for key in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[key] = '1'
import hashlib, json, traceback
from pathlib import Path
import cv2
from tools.pose_speedup_v01.common import HISTORY, RUN as V1, load, dump
from tools.pose_speedup_v01.regression import signature
from tools.pose_speedup_v01.surface_guard import SurfaceGuard
from tools.pose_mixed_joint.confirmation_shared_eval import audit
from tools.pose_joint_error.run_p3_baseline import sub_observation
from .run_visibility_prepared import OUT
TARGET = OUT / 'timing500'


def main():
    cv2.setNumThreads(1)
    if json.loads((TARGET / 'status.json').read_text())['state'] != 'COMPLETE':
        raise RuntimeError('Do not audit concurrently with clean population timing')
    config = json.loads((TARGET / 'config.json').read_text())
    data = Path(json.loads((HISTORY / 'execution_inputs.json').read_text())['active_data'])
    if hashlib.sha256((data / 'observations.jsonl').read_bytes()).hexdigest() != config['input_digest']:
        raise RuntimeError('Timed observations changed')
    observations = {r['frame_key']:r for r in load(data / 'observations.jsonl')}
    reference = {r['frame_key']:r['stages']['inference']['result']['prediction']
                 for r in load(V1 / 's1/r_work_development_v1/results.jsonl')}
    rows = load(TARGET / 'measurements.jsonl')
    keys = {(r['frame_key'],r['variant']) for r in rows}
    expected = {(key,name) for key in config['frames'] for name in config['variants']}
    if len(rows) != 1000 or keys != expected or len(keys) != len(rows):
        raise RuntimeError('Missing, duplicate or unregistered timed input')
    errors = []; candidates = {name:0 for name in config['variants']}
    for index,row in enumerate(rows):
        try:
            record = observations[row['frame_key']]; prediction = row['prediction']
            if len(record['observed_rois']) != 1:
                raise RuntimeError('Population audit is defined for the registered one-ROI data')
            audit(prediction, sub_observation(record,record['observed_rois'][0]))
            if len(SurfaceGuard().filter(prediction['candidates'],'timed_output')) != len(prediction['candidates']):
                raise RuntimeError('Invalid complete surface')
            if signature(prediction) != signature(reference[row['frame_key']]):
                raise RuntimeError('Different ordered output from fixed reference')
            candidates[row['variant']] += len(prediction['candidates'])
        except Exception:
            errors.append(dict(frame_key=row['frame_key'],variant=row['variant'],error=traceback.format_exc()))
        if (index+1) % 100 == 0:
            print(json.dumps(dict(audited=index+1,total=1000,errors=len(errors))),flush=True)
    unchanged = all(hashlib.sha256(Path(p).read_bytes()).hexdigest()==h for p,h in config['sources'].items())
    report = dict(measurements=1000,unique_frames=500,candidates_by_variant=candidates,
        errors=errors,sources_unchanged=unchanged,GT_loaded=False,passed=not errors and unchanged,
        auditor_digest=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    dump(TARGET / 'output_audit.json',report)
    print(json.dumps(report),flush=True)
    if not report['passed']:
        raise RuntimeError('Full-population output audit failed')


if __name__ == '__main__':
    main()
