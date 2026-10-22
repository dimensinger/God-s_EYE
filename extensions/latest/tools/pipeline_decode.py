"""独立读取进程：有信用额度的 mmap 槽位写入；stdout 仅发送帧元数据。"""
import json, os, sys, time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[3]))
import numpy as np
from core.shared.video_reader import VideoReader
import av
original=av.open
threads=int(os.environ.get('GODSEYE_THREADS','4'))
def opened(*a,**kw):
    c=original(*a,**kw)
    for s in c.streams.video:s.codec_context.thread_count=threads
    return c
av.open=opened
reader=VideoReader(sys.argv[1])
slots=Path(sys.argv[2]);fid=0
try:
    for line in sys.stdin:
        slot=int(line);start=time.perf_counter();ok,image=reader.read()
        if not ok:
            print(json.dumps(dict(eof=True)),flush=True);break
        if image.shape!=(1920,1080,3):raise ValueError('Unexpected image shape')
        target=np.load(slots/f'{slot}.npy',mmap_mode='r+',allow_pickle=False);target[:]=image
        print(json.dumps(dict(slot=slot,frame_id=fid,pts=reader.last_pts,timestamp=reader.last_timestamp_s,decode=time.perf_counter()-start)),flush=True)
        del target;fid+=1
finally:reader.release()
