import sys,json
from pathlib import Path
import av,numpy as np
from deployment import ROOT
sys.path[:0]=[str(ROOT/'test_1023/validation_20261023/source'),str(ROOT/'test_1023/v3r2_20261024_13p24')]
P=Path(__file__).parent/'runtime';video=P/'decoder_ffv1_test.mkv'
image=np.zeros((64,96,3),np.uint8);image[:,:,0]=37;image[:,:,1]=123;image[:,:,2]=219
with av.open(str(video),'w') as out:
 stream=out.add_stream('ffv1',rate=30);stream.width=96;stream.height=64;stream.pix_fmt='bgr0'
 for i in range(3):
  for packet in stream.encode(av.VideoFrame.from_ndarray(image,format='bgr24')):out.mux(packet)
 for packet in stream.encode():out.mux(packet)
from core.shared.video_reader import VideoReader
from gpu_decode import configure
configure(VideoReader);reader=VideoReader(str(video),color_conversion='lut');count=0
while True:
 ok,decoded=reader.read()
 if not ok:break
 assert np.array_equal(image,decoded);count+=1
assert count==3 and reader.decoder_backend=='cpu_fallback'
report=dict(frames=count,pixels_identical=True,backend=reader.decoder_backend,reason=reader.decoder_fallback_reason);reader.release();(P/'decoder_fallback.json').write_text(json.dumps(report,indent=2));print(json.dumps(report))
