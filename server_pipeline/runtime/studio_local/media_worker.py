"""Existing main environment supplies exact decoding and segmentation, one frame at a time."""
import os,sys,json,struct,contextlib,traceback,time
from pathlib import Path
P=Path(__file__).resolve().parent;T=P.parent/'test_1023';S=T/'validation_20261023/source'
os.sched_setaffinity(0,sorted(os.sched_getaffinity(0))[:max(1,int(os.environ.get('GODSEYE_CPU_LIMIT','16')))])
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='8'
sys.path[:0]=[str(T/'v3r2_20261024_13p24'),str(S),str(S/'extensions/latest/tools')]
import cv2,numpy as np
cv2.setNumThreads(8)
if sys.argv[1]=='decode':
 from exact_color import install
 from core.shared.video_reader import VideoReader
 install()
 from gpu_decode import configure
 configure(VideoReader)
 original_convert=VideoReader._frame_to_bgr
 def timed_convert(self,frame):
  tick=time.perf_counter();image=original_convert(self,frame);self._conversion_seconds=time.perf_counter()-tick;return image
 VideoReader._frame_to_bgr=timed_convert
 reader=VideoReader(sys.argv[2],color_conversion='lut')
 def send(meta,image=None):
  data=json.dumps(meta).encode();sys.stdout.buffer.write(struct.pack('<I',len(data)));sys.stdout.buffer.write(data)
  if image is not None:sys.stdout.buffer.write(np.ascontiguousarray(image).tobytes())
  sys.stdout.buffer.flush()
 send(dict(width=reader.get(3),height=reader.get(4),fps=reader.get(5),frames=reader.get(7),rotation=reader._rotation,hlg=reader.needs_conversion,decoder_backend=getattr(reader,'decoder_backend','cpu'),decoder_fallback_reason=getattr(reader,'decoder_fallback_reason',None)))
 fid=0
 try:
  while True:
   tick=time.perf_counter();ok,image=reader.read();read_seconds=time.perf_counter()-tick
   if not ok:break
   send(dict(id=fid,shape=image.shape,timestamp_s=reader.last_timestamp_s,pts=reader.last_pts,read_seconds=read_seconds,color_conversion_seconds=reader._conversion_seconds),image);fid+=1
  send(dict(eof=True,frames=fid))
 finally:reader.release()
elif sys.argv[1]=='segment':
 import torch
 torch.set_num_threads(8)
 torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
 from ultralytics import YOLO
 from mask_coordinates import unletterbox_binary
 with contextlib.redirect_stdout(sys.stderr):model=YOLO(sys.argv[2])
 for line in sys.stdin:
  try:
   req=json.loads(line)
   if req.get('close'):break
   image=cv2.imread(req['image']);mask=None;rotated=False
   with contextlib.redirect_stdout(sys.stderr):
    for rotate,conf in [(False,.25),(True,.1)]:
     view=cv2.rotate(image,cv2.ROTATE_90_COUNTERCLOCKWISE) if rotate else image
     result=model(view,imgsz=1280,conf=conf,verbose=False,device=os.environ.get('GODSEYE_DEVICE','cuda'),half=False)[0]
     if result.masks is not None:
      i=int(result.boxes.conf.cpu().numpy().argmax());mask=unletterbox_binary(result.masks.data[i].cpu().numpy().astype(np.uint8),view.shape[:2])*255
      if rotate:mask=cv2.rotate(mask,cv2.ROTATE_90_CLOCKWISE)
      rotated=rotate;break
   if mask is None:raise ValueError('分割模型未找到魔方，请人工补画遮罩')
   cv2.imwrite(req['output'],mask);print(json.dumps(dict(ok=True,rotated_recovery=rotated)),flush=True)
  except Exception:print(json.dumps(dict(ok=False,error=traceback.format_exc())),flush=True)

elif sys.argv[1]=='segment_batch':
 from segmentation_batch import run
 run(sys.argv[2],sys.argv[3])

elif sys.argv[1]=='segment_stream':
 from segmentation_stream import run
 run(sys.argv[2],sys.argv[3])
