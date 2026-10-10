"""Check every saved timing output after timing has finished; no ground truth."""
import os
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[key]='1'
import hashlib,json,traceback
from pathlib import Path
from tools.pose_speedup_v01.common import ROOT,HISTORY,RUN as V1,load,dump
from tools.pose_speedup_v01.regression import signature
from tools.pose_speedup_v01.surface_guard import SurfaceGuard
from tools.pose_mixed_joint.confirmation_shared_eval import audit
from tools.pose_joint_error.run_p3_baseline import sub_observation
OUT=ROOT/'artifacts/pose_speedup_v02/20260924_run001/timing_layers12_v3'

def main():
    import cv2
    cv2.setNumThreads(1)
    if json.loads((OUT/'status.json').read_text())['state']!='COMPLETE':
        raise RuntimeError('Do not audit concurrently with clean timing')
    config=json.loads((OUT/'config.json').read_text())
    rows=load(OUT/'measurements.jsonl')
    obs={r['frame_key']:r for r in load(HISTORY/'p1/A11/observations.jsonl')}
    refs={r['frame_key']:r['stages']['inference']['result']['prediction']
          for r in load(V1/'s1/r_work_development_v1/results.jsonl')}
    errors=[];counts={name:0 for name in config['variants']}
    expected=len(config['frames'])*config['rounds']*len(config['variants'])
    keys={(r['frame_key'],r['round'],r['variant']) for r in rows}
    if len(rows)!=expected or len(keys)!=expected:
        raise RuntimeError('Missing or duplicate timed outputs')
    for row in rows:
        try:
            prediction=row['prediction'];record=obs[row['frame_key']]
            if len(record['observed_rois'])!=1:
                raise RuntimeError('This saved diagnostic audit expects one ROI')
            audit(prediction,sub_observation(record,record['observed_rois'][0]))
            guard=SurfaceGuard()
            if len(guard.filter(prediction['candidates'],'timing_output'))!=len(prediction['candidates']):
                raise RuntimeError('Invalid complete white surface')
            if signature(prediction)!=signature(refs[row['frame_key']]):
                raise RuntimeError('Ordered pose output differs from fixed reference')
            counts[row['variant']]+=len(prediction['candidates'])
        except Exception:
            errors.append(dict(frame_key=row['frame_key'],round=row['round'],
                variant=row['variant'],error=traceback.format_exc()))
    unchanged=all(hashlib.sha256(Path(p).read_bytes()).hexdigest()==h
                  for p,h in config['sources'].items())
    summary=dict(measurements=len(rows),candidates_by_variant=counts,errors=errors,
        sources_unchanged=unchanged,GT_loaded=False,passed=not errors and unchanged,
        scope='Pose order, original point scores, visibility, complete surface, counts')
    dump(OUT/'output_audit.json',summary)
    print(json.dumps(summary,allow_nan=False),flush=True)
    if not summary['passed']:
        raise RuntimeError('Timing output audit failed')

if __name__=='__main__':
    main()
