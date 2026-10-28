"""Only load already converted pixels; this process has no video decoder."""
import json,sys,time
from pathlib import Path
import numpy as np
W=Path(__file__).resolve().parent;meta=json.loads((W/'cache_manifest.json').read_text());frames=np.load(meta['path'],mmap_mode='r',allow_pickle=False);slots=Path(sys.argv[2]);fid=0
while True:
 t=time.perf_counter();line=sys.stdin.readline();credit_wait=time.perf_counter()-t
 if not line:break
 if fid==len(meta['frames']):print(json.dumps(dict(eof=True)),flush=True);break
 slot=int(line);t=time.perf_counter();target=np.load(slots/f'{slot}.npy',mmap_mode='r+',allow_pickle=False);target[:]=frames[fid];del target
 row=dict(meta['frames'][fid],slot=slot,decode=time.perf_counter()-t,credit_wait=credit_wait,runtime=dict(predecoded=True,video_decode_calls=0) if fid==0 else None)
 print(json.dumps(row),flush=True);fid+=1
