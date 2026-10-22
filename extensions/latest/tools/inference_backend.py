"""主管线A/C共享的常驻模型工作进程，冻结姿态包隔离在进程内。"""
from pathlib import Path
import json
import subprocess
import os
import tempfile
import threading
import numpy as np
from core.shared.model_resources import REPO, worker_environment, pose_python

HERE = Path(__file__).parent / 'worker'

class InferenceBackend:
    def __init__(self,python_executable=None,minimum_distance=5.):
        if minimum_distance not in (2.,5.):raise ValueError('minimum_distance must be5 or experimental2')
        self.minimum_distance=minimum_distance
        self._temp=tempfile.TemporaryDirectory(prefix='godseye_top16_')
        self._stderr=open(Path(self._temp.name)/'worker.log','w+',encoding='utf8')
        self._lock=threading.Lock()
        command=[python_executable or pose_python(),'-u']
        if os.environ.get('YYF_OFFLINE_ENFORCE') == '1':
            bootstrap=os.environ.get('GODSEYE_OFFLINE_BOOTSTRAP')
            if not bootstrap or not Path(bootstrap).is_file():
                raise RuntimeError('Offline task requires its verified bootstrap')
            command += ['-S',bootstrap]
        command.append(str(HERE/'worker.py'))
        self._process=subprocess.Popen(command,
            cwd=HERE,env=worker_environment(),stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=self._stderr,text=True,encoding='utf8',bufsize=1)
        self.last_record=None;self.last_frame_id=None;self.last_result=None
        self.shared_frame_path=None
    def request(self,command,**kwargs):
        with self._lock:
            request=dict(command=command,minimum_distance=self.minimum_distance,**kwargs)
            try:
                self._process.stdin.write(json.dumps(request)+'\n');self._process.stdin.flush()
                line=self._process.stdout.readline()
            except (BrokenPipeError,OSError) as e:raise RuntimeError('Pose worker stopped') from e
            if not line:
                self._stderr.flush();self._stderr.seek(0)
                raise RuntimeError('Pose worker exited: '+self._stderr.read()[-4000:])
            answer=json.loads(line)
            if not answer['ok']:raise RuntimeError(answer['error'])
            self.last_result=answer['result'];return self.last_result
    def detect(self,obs):
        # Single producer: image transfer is lossless, one fixed temporary file.
        path=self.shared_frame_path
        if path is None:
            path=Path(self._temp.name)/'frame.npy';np.save(path,obs.image_bgr,allow_pickle=False)
        result=self.request('detect',image_npy=str(path),frame_key=str(obs.frame_id))
        self.last_record=result['record'];self.last_frame_id=obs.frame_id;return result
    def close(self):
        if self._process.poll() is None:
            try:self._process.stdin.write('{"command":"close"}\n');self._process.stdin.flush();self._process.wait(timeout=10)
            except (BrokenPipeError,OSError,subprocess.TimeoutExpired):self._process.kill();self._process.wait()
        self._process.stdin.close();self._process.stdout.close();self._stderr.close();self._temp.cleanup()
    def __enter__(self):return self
    def __exit__(self,*args):self.close()
