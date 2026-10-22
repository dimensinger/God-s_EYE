"""原版/LUT同一解码帧逐像素对比，完整527帧且核对冻结哈希。"""
import argparse,hashlib,json,sys,time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
from core.shared.video_reader import VideoReader
p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);a=p.parse_args()
if a.output.exists():raise FileExistsError(a.output)
base=Path('test/latest_integration/yyf_frozen');hashes=json.loads((base/'bgr.json').read_text());spec=json.loads((base/'input.json').read_text())
assert hashlib.sha256(Path(spec['video']).read_bytes()).hexdigest()==spec['video_sha256']
r=VideoReader(spec['video']);lut=VideoReader(spec['video'],color_conversion='lut');lut.release()
rows=[];failure=None
for i,frame in enumerate(r._decoder):
    tick=time.perf_counter();reference=r._display_frame(frame);tref=time.perf_counter()-tick
    tick=time.perf_counter();fast=lut._display_frame(frame);tfast=time.perf_counter()-tick
    digest=hashlib.sha256(reference.tobytes()).hexdigest()
    if digest!=hashes[i]:raise ValueError(f'Reference pixels differ from frozen frame {i}')
    if not np.array_equal(reference,fast):
        delta=np.abs(reference.astype(np.int16)-fast.astype(np.int16))
        failure=dict(frame_id=i,different_pixels=int(np.any(delta,axis=2).sum()),maximum_channel_error=int(delta.max()));break
    rows.append(dict(frame_id=i,sha256=digest,reference_seconds=tref,lut_seconds=tfast))
    if (i+1)%50==0:print(json.dumps(dict(frames=i+1)),flush=True)
r.release()
result=dict(status='PASS' if failure is None and len(rows)==527 else 'FAIL',failure=failure,frames=len(rows),rows=rows,scope='Paired conversion microbenchmark, common decoded frames; not end-to-end')
a.output.parent.mkdir(parents=True,exist_ok=True)
with a.output.open('x') as f:json.dump(result,f,indent=2)
print(result['status']);raise SystemExit(0 if result['status']=='PASS' else 1)
