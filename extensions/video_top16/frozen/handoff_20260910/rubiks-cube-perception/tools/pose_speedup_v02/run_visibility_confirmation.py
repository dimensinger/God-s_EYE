"""One frozen independent comparison; actual reference and new inference precede GT."""
import os
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[key]='1'
import argparse, hashlib, json
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed
from tools.pose_speedup_v01.common import load, dump
from tools.pose_speedup_v01.result_journal import Journal
from tools.pose_speedup_v01.pipeline_variants import invoke
from tools.pose_speedup_v01.regression import signature
from tools.pose_speedup_v01 import pipeline_regression as runner
from tools.pose_speedup_v01.surface_guard import SurfaceGuard
from tools.pose_mixed_joint.confirmation_shared_eval import audit
from tools.pose_mixed_joint.judge_cache import MemoJudge
from tools.pose_joint_error.run_p3_baseline import sub_observation
from .run_visibility_prepared import OUT, NAME, predict
from .build_visibility_confirmation import DATA
RESULTS=OUT/'final_confirmation_run'


def checked_output(prediction,record):
    if len(record['observed_rois'])!=1:
        raise RuntimeError('Independent confirmation was registered for one ROI')
    result=audit(prediction,sub_observation(record,record['observed_rois'][0]))
    if len(SurfaceGuard().filter(prediction['candidates'],'confirmation_output'))!=len(prediction['candidates']):
        raise RuntimeError('Invalid full white surface in confirmation')
    return result


def worker(task):
    index,record,truth,cfg=task
    import cv2
    cv2.setNumThreads(1)
    journal=Journal(RESULTS/'frames'/('%04d.jsonl'%index))
    reference=journal.call('reference_inference',lambda:invoke(record,cfg,'R_work'))
    new=journal.call('inference',lambda:predict(record,cfg))
    if reference['state']=='COMPLETE':
        journal.call('reference_audit',lambda:checked_output(reference['result']['prediction'],record))
    if new['state']=='COMPLETE':
        journal.call('audit',lambda:checked_output(new['result']['prediction'],record))
    # GT is first read after both actual inference calls and output checks above.
    judge=MemoJudge(truth)
    if reference['state']=='COMPLETE':
        journal.call('reference_judge',lambda:judge(reference['result']['prediction']))
    identical=(reference['state']==new['state']=='COMPLETE' and
        signature(reference['result']['prediction'])==signature(new['result']['prediction']))
    if new['state']=='COMPLETE':
        def judge_new():
            prior=journal.completed.get('reference_judge',{})
            if identical and prior.get('state')=='COMPLETE':
                return prior['result']
            return judge(new['result']['prediction'])
        journal.call('judge',judge_new)
    event=journal.completed.get('reference_judge',{})
    ref_judge=event.get('result',dict(top16_hit=False,first_hit_rank=None,candidates=[],reference_failed=True))
