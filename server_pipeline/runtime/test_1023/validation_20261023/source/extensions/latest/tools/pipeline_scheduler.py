"""有界跨帧调度：独立读取/姿态进程，主进程执行颜色；线程仅调度 IPC。"""
import json, os, queue, subprocess, sys, tempfile, threading, time
from pathlib import Path
from types import SimpleNamespace
import numpy as np

class BoundedPipeline:
    def __init__(self,video,capacity,prepare):
        self.stop=threading.Event();self.error=None;self.capacity=capacity
        self.decoded=queue.Queue(capacity);self.ready=queue.Queue(capacity)
        self.metrics=dict(decoded_peak=0,ready_peak=0,decode_queue_block_seconds=0.,pose_queue_block_seconds=0.,consumer_wait_seconds=0.,decoder_credit_wait_seconds=0.,pose_input_wait_seconds=0.)
        self.temp=tempfile.TemporaryDirectory(prefix='godseye_frames_')
        self.slots=Path(self.temp.name)
        for i in range(2*capacity+3):
            a=np.lib.format.open_memmap(self.slots/f'{i}.npy',mode='w+',dtype=np.uint8,shape=tuple(json.loads(os.environ['GODSEYE_FRAME_SHAPE'])));del a
        self.log=open(self.slots/'decode.log','w+')
        self.child=subprocess.Popen([sys.executable,'-u','-S',os.environ['GODSEYE_OFFLINE_BOOTSTRAP'],str(Path(__file__).with_name('pipeline_decode.py')),str(video),str(self.slots)],stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=self.log,text=True,bufsize=1)
        for i in range(2*capacity+3):self.child.stdin.write(str(i)+'\n')
        self.child.stdin.flush()
        self.prepare=prepare
        self.threads=[threading.Thread(target=self._read,daemon=True),threading.Thread(target=self._pose,daemon=True)]
        for t in self.threads:t.start()
    def put(self,q,item,metric):
        start=time.perf_counter()
        while not self.stop.is_set():
            try:q.put(item,timeout=.1);break
            except queue.Full:continue
        self.metrics[metric]+=time.perf_counter()-start
        self.metrics['decoded_peak' if q is self.decoded else 'ready_peak']=max(q.qsize(),self.metrics['decoded_peak' if q is self.decoded else 'ready_peak'])
    def get(self,q):
        while not self.stop.is_set():
            if self.error:raise RuntimeError('Pipeline stage failed') from self.error
            try:return q.get(timeout=.1)
            except queue.Empty:continue
        raise RuntimeError('Pipeline cancelled') from self.error
    def _read(self):
        try:
            eof=False
            for line in self.child.stdout:
                packet=json.loads(line)
                if packet.get('eof'):eof=True;break
                if packet.get('runtime'):self.metrics['decoder_runtime']=packet['runtime']
                self.metrics['decoder_credit_wait_seconds']+=packet.get('credit_wait',0.)
                self.put(self.decoded,packet,'decode_queue_block_seconds')
            if not eof:
                self.log.flush();self.log.seek(0);raise RuntimeError(self.log.read()[-4000:])
            self.put(self.decoded,None,'decode_queue_block_seconds')
        except BaseException as e:self.error=e
    def _pose(self):
        try:
            while True:
                tick=time.perf_counter();packet=self.get(self.decoded)
                self.metrics['pose_input_wait_seconds']+=time.perf_counter()-tick
                if packet is None:self.put(self.ready,None,'pose_queue_block_seconds');return
                path=self.slots/f"{packet['slot']}.npy"
                image=np.load(path,mmap_mode='r',allow_pickle=False)
                packet.update(self.prepare(packet,image,path))
                self.put(self.ready,packet,'pose_queue_block_seconds')
        except BaseException as e:self.error=e
    def next(self):
        t=time.perf_counter();p=self.get(self.ready);self.metrics['consumer_wait_seconds']+=time.perf_counter()-t
        return p
    def release(self,packet):
        if self.child.poll() is None:
            try:self.child.stdin.write(str(packet['slot'])+'\n');self.child.stdin.flush()
            except BrokenPipeError:pass
    def close(self):
        self.stop.set()
        if self.child.poll() is None:self.child.terminate()
        try:self.child.wait(timeout=10)
        except subprocess.TimeoutExpired:self.child.kill();self.child.wait()
        for t in self.threads:t.join(timeout=10)
        self.child.stdin.close();self.child.stdout.close();self.log.close();self.temp.cleanup()

class PreparedSolver:
    """姿态已在同一帧事务中完成；复用原门控/颜色调用链，不再推理。"""
    def process(self,obs):pass
