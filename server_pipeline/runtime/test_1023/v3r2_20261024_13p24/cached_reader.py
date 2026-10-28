import json,os
from pathlib import Path
from types import SimpleNamespace
W=Path(__file__).resolve().parent
class CachedVideoReader:
 def __init__(self,*args,**kwargs):
  self.metadata=json.loads((W/'cache_manifest.json').read_text());self._rotation=self.metadata['rotation'];self.needs_conversion=self.metadata['hlg_conversion'];self.last_pts=None;self.last_timestamp_s=None
  self._stream=SimpleNamespace(average_rate=self.metadata['average_rate'],codec_context=SimpleNamespace(thread_count=int(os.environ.get('GODSEYE_THREADS','4'))))
 def get(self,prop):return {3:self.metadata['shape'][2],4:self.metadata['shape'][1],5:self.metadata['fps'],7:self.metadata['shape'][0]}.get(prop,0)
 def release(self):pass

def warm_models(detector,solver,segmenter,synthesizer,K,output):
 import time,numpy as np,cv2
 from core.pipeline.observation import FrameObservation
 t=time.perf_counter();meta=json.loads((W/'cache_manifest.json').read_text());cache=np.load(meta['path'],mmap_mode='r',allow_pickle=False)
 im=cache[0].copy();obs=FrameObservation(0,im,cv2.cvtColor(im,cv2.COLOR_BGR2GRAY))
 detector.process(obs);solver.process(obs);segmenter.process_batch([obs]);synthesizer.process(obs)
 result=dict(seconds=time.perf_counter()-t,used_frame=0,outputs_reused_in_timed_pass=False)
 (output/'warmup.json').write_text(json.dumps(result,indent=2));return result
