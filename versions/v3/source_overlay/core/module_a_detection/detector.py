"""Module A生产检测器：新定位与关键点模型，不接受旧YOLO权重参数。"""
import numpy as np
from core.pipeline.interfaces import BaseDetector
from core.shared.inference_backend import InferenceBackend

def apply_detection(obs,record):
    """将xyxy定位框写为xywh；关键点保持原图像素坐标。"""
    obs.context_color_roi_xyxy=record.get('roi_xyxy')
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


class KeypointDetector(BaseDetector):
    """将新视觉模型结果写入FrameObservation；可与C共用常驻backend。"""
    def __init__(self, *, backend=None, python_executable=None):
        self.backend = backend
        self.python_executable = python_executable
        self._owns_backend = backend is None

    def process(self, obs, raw_labels=None):
        if raw_labels is not None:
            if not isinstance(raw_labels, dict) or 'points' not in raw_labels:
                raise ValueError('raw_labels需要新视觉模型record，不接受旧YOLO张量')
            record = raw_labels
            if self.backend is not None:
                self.backend.last_record = record
                self.backend.last_frame_id = obs.frame_id
        else:
            if self.backend is None:
                self.backend = InferenceBackend(python_executable=self.python_executable)
            record = self.backend.detect(obs)['record']
        apply_detection(obs, record)

    def close(self):
        if self._owns_backend and self.backend is not None:
            self.backend.close()
            self.backend = None

    def __enter__(self): return self
    def __exit__(self, *args): self.close()
