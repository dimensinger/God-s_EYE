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
reader=VideoReader(sys.argv[1],color_conversion=os.environ.get('GODSEYE_COLOR_CONVERSION','reference'))
slots=Path(sys.argv[2]);fid=0
import cv2
from threadpoolctl import threadpool_info
runtime=dict(decoder_threads=reader._stream.codec_context.thread_count,cv_threads=cv2.getNumThreads(),threadpools=threadpool_info())
try:
    while True:
        wait_started=time.perf_counter();line=sys.stdin.readline();credit_wait=time.perf_counter()-wait_started
        if not line:break
        slot=int(line);start=time.perf_counter();ok,image=reader.read()
        if not ok:
            print(json.dumps(dict(eof=True)),flush=True);break
        if image.shape!=tuple(json.loads(os.environ['GODSEYE_FRAME_SHAPE'])):raise ValueError('Unexpected image shape')
        target=np.load(slots/f'{slot}.npy',mmap_mode='r+',allow_pickle=False);target[:]=image
        print(json.dumps(dict(slot=slot,frame_id=fid,pts=reader.last_pts,timestamp=reader.last_timestamp_s,decode=time.perf_counter()-start,credit_wait=credit_wait,runtime=runtime if fid==0 else None)),flush=True)
        del target;fid+=1
finally:reader.release()
