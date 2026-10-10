"""Adapters for development/current's existing FrameObservation and ABCs.

Frozen legacy geometry is loaded only in a persistent subprocess: importing this
module cannot replace the host repository's core package or change its schemas.
"""
from pathlib import Path
import json,subprocess,sys,tempfile,threading,os
import numpy as np
from core.pipeline.interfaces import BaseDetector,BaseGeometrySolver

HERE=Path(__file__).resolve().parent
from .resources import worker_environment, pose_python

class Backend:
    def __init__(self,python_executable=None,minimum_distance=5.):
        if minimum_distance not in (2.,5.):raise ValueError('minimum_distance must be5 or experimental2')
        self.minimum_distance=minimum_distance
        self._temp=tempfile.TemporaryDirectory(prefix='godseye_top16_')
        self._stderr=open(Path(self._temp.name)/'worker.log','w+',encoding='utf8')
        self._lock=threading.Lock()
        self._process=subprocess.Popen([python_executable or pose_python(),'-u',str(HERE/'worker.py')],
            cwd=HERE,env=worker_environment(),stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=self._stderr,text=True,encoding='utf8',bufsize=1)
        self.last_record=None;self.last_frame_id=None;self.last_result=None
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

def apply_detection(obs,record):
    """Convert xyxy to the existing xywh box contract, all points in native pixels."""
    box=record.get('locator_box_xyxy')
    obs.cube_bbox=None if box is None else tuple(int(v) for v in (box[0],box[1],box[2]-box[0],box[3]-box[1]))
    obs.cube_confidence=record.get('locator_confidence')
    def points(kind):return np.asarray([p['xy_full'] for p in record['points'] if p['kind']==kind],np.float64).reshape(-1,2)
    obs.centers_2d=points('center');obs.corners_2d=points('vertex')
    obs.raw_centers_2d=obs.centers_2d.copy();obs.raw_corners_2d=obs.corners_2d.copy()
    raw=[]
    if box is not None:raw.append([*box,0,record.get('locator_confidence') or 0.])
    for p in record['points']:
        x,y=p['xy_full'];raw.append([x,y,x,y,1 if p['kind']=='center' else 2,p['confidence']])
    obs.raw_detections=np.asarray(raw,np.float64).reshape(-1,6)

def apply_pose(obs,result):
    """Write Top1 into the unchanged bus; Top16 remain on solver.last_result."""
    obs.rvec=obs.tvec=obs.axis=obs.theta1_deg=obs.theta2_deg=None
    obs.unreliable_layers=None
    obs.refined_corners=None if obs.corners_2d is None else obs.corners_2d.copy()
    candidates=result['prediction']['candidates']
    if not candidates:return
    c=candidates[0]
    obs.rvec=np.asarray(c['rvec'],float).reshape(3,1);obs.tvec=np.asarray(c['tvec'],float).reshape(3,1)
    obs.axis=c['axis'];obs.theta1_deg=float(c['theta1_deg']);obs.theta2_deg=float(c['theta2_deg'])

class VideoTop16Detector(BaseDetector):
    def __init__(self,backend):self.backend=backend
    def process(self,obs,raw_labels=None):
        if raw_labels is not None:
            if not isinstance(raw_labels,dict) or 'points' not in raw_labels:raise ValueError('raw_labels must be this backend frontend record or None')
            record=raw_labels;self.backend.last_record=record;self.backend.last_frame_id=obs.frame_id
        else:record=self.backend.detect(obs)['record']
        apply_detection(obs,record)

class VideoTop16GeometrySolver(BaseGeometrySolver):
    def __init__(self,backend,camera_matrix,dist_coeffs=None):
        self.backend=backend;self.K=np.asarray(camera_matrix,float)
        if np.any(np.asarray(dist_coeffs if dist_coeffs is not None else [0.],float)!=0):raise ValueError('Rectify image and K first; nonzero distortion is unsupported')
        self.last_result=None
    def process(self,obs):
        if self.backend.last_frame_id!=obs.frame_id or self.backend.last_record is None:
            raise ValueError('Run paired VideoTop16Detector on this observation first')
        self.last_result=self.backend.request('pose',record=self.backend.last_record,K=self.K.tolist())
        apply_pose(obs,self.last_result)
