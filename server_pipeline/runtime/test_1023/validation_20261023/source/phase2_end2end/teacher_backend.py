"""显式近距教师实验，主管线及冻结资源保持原样。"""
import json
from pathlib import Path
import subprocess
import tempfile
import threading
from core.shared.inference_backend import InferenceBackend
from core.shared.model_resources import worker_environment,pose_python

class NearTeacherBackend(InferenceBackend):
    def __init__(self):
        self.minimum_distance=2.
        self._temp=tempfile.TemporaryDirectory(prefix='phase2_teacher_')
        self._stderr=open(Path(self._temp.name)/'worker.log','w+',encoding='utf8')
        self._lock=threading.Lock()
        worker=Path(__file__).with_name('teacher_worker.py')
        self._process=subprocess.Popen([pose_python(),'-u',str(worker)],cwd=worker.parents[1],
            env=worker_environment(),stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=self._stderr,
            text=True,encoding='utf8',bufsize=1)
        self.last_record=None;self.last_frame_id=None;self.last_result=None
