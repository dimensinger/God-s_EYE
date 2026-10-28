import os,sys,json,time
from pathlib import Path
from deployment import ROOT
sys.path[:0]=[str(ROOT/'test_1023/v3r2_20261024_13p24'),str(ROOT/'test_1023/validation_20261023/source')]
import numpy as np
from core.shared.video_reader import VideoReader
from exact_color import install
install()
video=ROOT/'test_1023/test_videos/0ecc9b8d566f48d53bc2e21e904dc04c_raw.mp4'
cpu=VideoReader(str(video),color_conversion='lut')
cpu_method=VideoReader._frame_to_bgr
from gpu_decode import configure
os.environ['GODSEYE_DEVICE']='cuda';configure(VideoReader)
# CPU reader retains the pre-GPU conversion method for a genuine comparison.
from types import MethodType
import exact_color
report=dict(frames=0,different_frames=0,different_values=0,max_difference=0,cpu_seconds=0.,gpu_seconds=0.)
# install captured CPU method again separately before restoring the GPU method.
gpu_method=VideoReader._frame_to_bgr
# Rebuild CPU converter class from exact_color's original install closure.
cpu._frame_to_bgr=MethodType(cpu_method,cpu)
gpu=VideoReader(str(video),color_conversion='lut')
for fid in range(1000000):
 tick=time.perf_counter();a,x=cpu.read();report['cpu_seconds']+=time.perf_counter()-tick
 tick=time.perf_counter();b,y=gpu.read();report['gpu_seconds']+=time.perf_counter()-tick
 assert a==b,('frame count differs',fid)
 if not a:break
 assert x.shape==y.shape and cpu.last_pts==gpu.last_pts,(fid,x.shape,y.shape)
 delta=np.abs(x.astype(np.int16)-y.astype(np.int16));n=int(np.count_nonzero(delta));report['different_frames']+=bool(n);report['different_values']+=n;report['max_difference']=max(report['max_difference'],int(delta.max()));report['frames']+=1
 if fid%100==0:print(json.dumps(report),flush=True)
cpu.release();gpu.release()
(Path(__file__).parent/'runtime/decode_parity.json').write_text(json.dumps(report,indent=2));print(json.dumps(report),flush=True)
