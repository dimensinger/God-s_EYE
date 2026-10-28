import os
os.sched_setaffinity(0, sorted(os.sched_getaffinity(0))[:8])
for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','GODSEYE_THREADS']:os.environ[k]='8'
from pathlib import Path
import sys,json,time
W=Path(__file__).resolve().parent;D=W.parent/'diagnosis_20261023';S=W.parent/'validation_20261023/source'
(W/'calibration/generated').mkdir(parents=True,exist_ok=True)

sys.path[:0]=[str(S),str(S/'extensions/latest/tools')]
c=json.loads((D/'locator_recovery.runtime-f647y65_/config.json').read_text());c['video']=str(W.parent/'test_videos/0ecc9b8d566f48d53bc2e21e904dc04c_raw.mp4');c['generated_output']=str(W/'calibration/generated');c['cache_dir']=str(W/'calibration/cache');(W/'calibration').mkdir(exist_ok=True)
c['threads']=8
cp=W/'calibration/config.json';cp.write_text(json.dumps(c));os.environ.update(GODSEYE_NEW_PATHS_JSON=str(cp),YYF_LAYER_MODE='unwrapped',ORT_DISABLE_TELEMETRY='1',GODSEYE_OFFLINE_BOOTSTRAP=str(S/'extensions/latest/offline/bootstrap.py'),YYF_OFFLINE_ENFORCE='1',YYF_OFFLINE_LOG=str(W/'calibration/offline.jsonl'))
os.environ.update(GODSEYE_TOP16_ASSETS=c['top16_assets'], GODSEYE_CUBE_POLISH_LIBRARY=c['cube_polish'])
import numpy as np,cv2
cv2.setNumThreads(8)
import inference_backend
inference_backend.HERE=Path('/mnt/d/Projects/other/GodsEye/test_1023/v3r2_20261024_13p24/worker')
from inference_backend import InferenceBackend
from cached_reader import CachedVideoReader as VideoReader
from exact_color import install
install()
from core.pipeline.observation import FrameObservation
from core.module_a_detection import KeypointDetector
from core.module_c_pose.top16_solver import Top16GeometrySolver
from core.pipeline.diagnostics import serializable
r=VideoReader(str(W.parent/'test_videos/0ecc9b8d566f48d53bc2e21e904dc04c_raw.mp4'),color_conversion='lut')
t=time.perf_counter();b=InferenceBackend(python_executable=c['pose_python']);b.request('initialize');print('initialized',flush=True);det=KeypointDetector(backend=b)
width,height=int(r.get(3)),int(r.get(4));seed=1600.;K=np.array([[seed,0,width/2],[0,seed,height/2],[0,0,1.]]);(W/'video_info.json').write_text(json.dumps(dict(width=width,height=height,fps=float(r._stream.average_rate),rotation=r._rotation,hlg_conversion=r.needs_conversion,K_seed=K.tolist(),video=str(W.parent/'test_videos/0ecc9b8d566f48d53bc2e21e904dc04c_raw.mp4'))));print('VIDEO',width,height,flush=True)
sol=Top16GeometrySolver(K,backend=b);rows=[]
cache_meta=json.loads((W/"cache_manifest.json").read_text());cache=np.load(cache_meta["path"],mmap_mode="r",allow_pickle=False)
sample_ids=np.unique(np.r_[np.linspace(0,min(120,len(cache)-1),17),np.linspace(0,len(cache)-1,33)].astype(int)).tolist()
for fid in sample_ids:
 im=cache[fid].copy();obs=FrameObservation(fid,im,cv2.cvtColor(im,cv2.COLOR_BGR2GRAY));det.process(obs)
 if obs.cube_bbox is None:
  print('skip missing ROI',fid,flush=True);continue
 sol.process(obs)
 row=dict(frame_id=fid,record=b.last_record,prediction=sol.last_result);rows.append(serializable(row));cv2.imwrite(str(W/'calibration'/f'f{fid}.jpg'),im)
 print('frame',fid,'points',len(row['record']['points']),flush=True)
 (W/'calibration/poses.json').write_text(json.dumps(rows))
b.close();r.release();(W/'calibration/timing.json').write_text(json.dumps(dict(seconds=time.perf_counter()-t,K_seed=K.tolist())))



