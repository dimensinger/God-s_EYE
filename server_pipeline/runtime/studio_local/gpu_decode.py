"""NVDEC decode and byte-preserving HLG LUT on CUDA; no resizing or frame dropping."""
import os,time
from pathlib import Path
import numpy as np

def configure(VideoReader):
 if os.environ.get('GODSEYE_DEVICE','cuda')!='cuda':return
 import av,torch
 from av.codec.hwaccel import HWAccel
 original_open=av.open
 metadata={};fallback=[False]
 def gpu_open(*args,**kwargs):
  with original_open(*args,**kwargs) as probe:
   cc=probe.streams.video[0].codec_context
   metadata.update(hlg=cc.color_trc==18 and cc.color_primaries==9 and cc.pix_fmt in ('yuv420p10le','yuv422p10le','yuv444p10le'))
  if not fallback[0]:kwargs['hwaccel']=HWAccel(device_type='cuda',allow_software_fallback=False)
  return original_open(*args,**kwargs)
 av.open=gpu_open
 base_init=VideoReader.__init__
 def initialize(self,*args,**kwargs):
  self.decoder_backend='nvdec';self.decoder_fallback_reason=None
  try:base_init(self,*args,**kwargs)
  except (av.FFmpegError,RuntimeError,ValueError,NotImplementedError) as exc:
   if getattr(self,'_container',None) is not None:self._container.close()
   fallback[0]=True;self.decoder_backend='cpu_fallback';self.decoder_fallback_reason=str(exc)
   base_init(self,*args,**kwargs)
  self._needs_conversion=metadata['hlg']
  if self._needs_conversion:
   import colour
   self._cs_2020=colour.models.RGB_COLOURSPACE_BT2020;self._cs_709=colour.models.RGB_COLOURSPACE_BT709
 VideoReader.__init__=initialize
 original=VideoReader._frame_to_bgr
 table=[None]
 cache=Path(__file__).parent/'runtime/hlg_exact.npy';cache.parent.mkdir(exist_ok=True)
 def convert(self,frame):
  if not self._needs_conversion:return original(self,frame)
  if table[0] is None:
   import exact_color
   if cache.exists():exact_color.TABLE=np.load(cache)
   else:
    original(self,frame)
    np.save(cache,exact_color.TABLE)
   table[0]=torch.from_numpy(exact_color.TABLE).to('cuda')
  # Hardware surfaces download as p010; canonicalize layout before the exact RGB conversion.
  if frame.format.name=='p010le':frame=frame.reformat(format='yuv420p10le')
  rgb=frame.to_ndarray(format='rgb24')
  from gpu_lut import lookup
  return lookup(np.ascontiguousarray(rgb),table[0])
 VideoReader._frame_to_bgr=convert
