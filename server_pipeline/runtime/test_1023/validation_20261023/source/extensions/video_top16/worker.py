"""Persistent JSON-lines worker, keeps frozen core namespace outside host process."""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMBA_NUM_THREADS'):os.environ[k]='1'
import json,sys,traceback,contextlib
import numpy as np

def encode(v):
    if isinstance(v,np.ndarray):return v.tolist()
    if isinstance(v,np.generic):return v.item()
    raise TypeError(type(v).__name__)

def serve():
    front=None;pose=None
    for line in sys.stdin:
        try:
            req=json.loads(line);cmd=req['command']
            if cmd=='close':break
            with contextlib.redirect_stdout(sys.stderr):
                import cv2,torch
                from threadpoolctl import threadpool_limits
                from frontend import Frontend,native_observation
                cv2.setNumThreads(1);torch.set_num_threads(1)
                with threadpool_limits(limits=1):
                    record=req.get('record');timing={}
                    if cmd in ('detect','image'):
                        if front is None:front=Frontend()
                        image=np.load(req['image_npy'],allow_pickle=False)
                        front.locator.prepare([image])
                        record,timing=front.detect(image,dict(frame_key=req.get('frame_key','frame'),image_size=[image.shape[1],image.shape[0]]))
                    if cmd in ('pose','image'):
                        if pose is None:
                            from pose_runtime import PoseRuntime
                            pose=PoseRuntime(float(req.get('minimum_distance',5.)))
                        if float(req.get('minimum_distance',5.))!=pose.base.pose_cfg['distance_range'][0]:raise ValueError('Distance setting is fixed for worker lifetime')
                        observation=req.get('observation') or native_observation(record,req['K'])
                        prediction,selection,pt=pose.infer(observation)
                        result=dict(record=record,prediction=prediction,selection=selection,pose_timing=pt,timing=timing)
                        if req.get('diagnostics', False):
                            import time
                            started = time.perf_counter()
                            result['diagnostics'] = pose.diagnose(observation, prediction)
                            result['diagnostics_ms'] = (time.perf_counter() - started) * 1000
                    elif cmd=='detect':result=dict(record=record,timing=timing)
                    else:raise ValueError('Unknown command')
            print(json.dumps(dict(ok=True,result=result),default=encode),flush=True)
        except Exception:print(json.dumps(dict(ok=False,error=traceback.format_exc())),flush=True)

if __name__=='__main__':serve()
