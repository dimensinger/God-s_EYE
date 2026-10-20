"""Isolated original matching diagnostics; does not run baseline pose inference."""
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMBA_NUM_THREADS'):
    os.environ[key]='4'
import sys,json,contextlib,traceback
from pathlib import Path
ROOT=Path(__file__).resolve().parents[3]
sys.path[:0]=[str(ROOT/'extensions/video_top16'),
              str(Path(__file__).parent), str(Path(__file__).parent)]


def serve():
    # Imports are isolated from the new engine's identically named modules.
    with contextlib.redirect_stdout(sys.stderr):
        import numpy as np
        import cv2
        from threadpoolctl import threadpool_limits
        threadpool_limits(limits=4);cv2.setNumThreads(4)
        from pose_runtime import PoseRuntime,prepare_observation,cv
        from tools.pose_speedup_v041.refine import input_points
        from new_pose_adapter import native_result
        for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMBA_NUM_THREADS'):
            os.environ[key]='4'
        import torch,numba
        threadpool_limits(limits=4);torch.set_num_threads(4);numba.set_num_threads(4);cv2.setNumThreads(4)
    for line in sys.stdin:
        try:
            request=json.loads(line)
            if request['command']=='close':break
            if request['command']!='evaluate':raise ValueError('Only real evaluation is supported')
            with contextlib.redirect_stdout(sys.stderr):
                observation=request['observation']
                data,reason=input_points(prepare_observation(observation))
                if data is None:raise ValueError('Original matching input unavailable: '+reason)
                def cost_evaluator(_observation,candidate):
                    cv.LAMBDA=256.
                    q=np.r_[candidate['rvec'],candidate['tvec'],np.deg2rad([candidate['theta1_deg'],candidate['theta2_deg']])]
                    return cv.assign(q,data)[0]
                result=native_result(observation,request['prediction'],cost_evaluator=cost_evaluator,
                                     diagnoser=PoseRuntime.diagnose)
            print(json.dumps(dict(ok=True,result=result),default=lambda v:v.tolist()),flush=True)
        except Exception:
            print(json.dumps(dict(ok=False,error=traceback.format_exc())),flush=True)


if __name__=='__main__':serve()
