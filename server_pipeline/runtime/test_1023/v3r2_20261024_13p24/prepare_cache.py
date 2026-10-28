import os,sys,time,json,hashlib,tempfile
from pathlib import Path
START=time.perf_counter()
os.sched_setaffinity(0,sorted(os.sched_getaffinity(0))[:8])
for k in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS']:os.environ[k]='8'
W=Path(__file__).resolve().parent;S=W.parent/'validation_20261023/source';sys.path[:0]=[str(W),str(S)]
import numpy as np,cv2,av
cv2.setNumThreads(8)
from exact_color import install
install()
from core.shared.video_reader import VideoReader
opened=av.open
def open_video(*a,**kw):
 c=opened(*a,**kw)
 for s in c.streams.video:s.codec_context.thread_count=8
 return c
av.open=open_video
video=W.parent/'test_videos/0ecc9b8d566f48d53bc2e21e904dc04c_raw.mp4';reader=VideoReader(str(video),color_conversion='lut')
header_count=int(reader.get(7));count=json.loads((W/'case.json').read_text())['decoded_frames'];assert count>0
shape=(count,int(reader.get(4)),int(reader.get(3)),3);directory=Path(tempfile.mkdtemp(prefix='godseye_v3_13p24_'));path=directory/'frames.npy'
cache=np.lib.format.open_memmap(path,mode='w+',dtype=np.uint8,shape=shape)
print('VIDEO',shape,'fps',float(reader._stream.average_rate),'HLG',reader.needs_conversion,flush=True)
tick=time.perf_counter();frames=[]
for i in range(count):
 ok,im=reader.read();assert ok and im.shape==shape[1:]
 cache[i]=im;frames.append(dict(frame_id=i,pts=reader.last_pts,timestamp=reader.last_timestamp_s,bgr_sha256=hashlib.sha256(im.tobytes()).hexdigest()))
 if (i+1)%100==0:print('cached',i+1,flush=True)
assert not reader.read()[0],'Video contains more frames than header';cache.flush()
meta=dict(header_frames=header_count,actual_frames=count,path=str(path),video=str(video),video_sha256=hashlib.sha256(video.read_bytes()).hexdigest(),shape=shape,frames=frames,fps=reader.get(5),average_rate=float(reader._stream.average_rate),rotation=reader._rotation,hlg_conversion=reader.needs_conversion,cache_bytes=int(cache.nbytes),decode_and_cache_seconds=time.perf_counter()-tick,preparation_wall_seconds=time.perf_counter()-START)
reader.release();del cache
(W/'cache_manifest.json').write_text(json.dumps(meta,indent=2));print(json.dumps({k:v for k,v in meta.items() if k!='frames'}),flush=True)
