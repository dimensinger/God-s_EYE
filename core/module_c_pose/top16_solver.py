"""生产Module C：输入原图关键点，通过隔离工作进程解算Top16姿态。"""
import warnings
import numpy as np

from core.pipeline.interfaces import BaseGeometrySolver
from core.shared.cube_model import AXIS_MAP
from core.shared.inference_backend import InferenceBackend
from .pose_output import apply_pose
from .reliability import assess_pose


def observation_record(obs):
    """适配任意现有检测器的关键点，保留置信度和原图像素坐标。"""
    h, w = obs.image_bgr.shape[:2]
    if obs.cube_bbox is None:
        return dict(frame_key=str(obs.frame_id), image_size=[w, h], points=[],
                    locator_box_xyxy=None, roi_xyxy=None)
    x, y, bw, bh = obs.cube_bbox
    box = [x, y, x+bw, y+bh]
    roi = [max(0., x-.25*bw), max(0., y-.25*bh),
           min(float(w), x+1.25*bw), min(float(h), y+1.25*bh)]
    points = []
    for kind, values, cls in [('center', obs.centers_2d, 1), ('vertex', obs.corners_2d, 2)]:
        for xy in ([] if values is None else values):
            confidence = 1.
            if obs.raw_detections is not None:
                raw = obs.raw_detections[obs.raw_detections[:, 4] == cls]
                if len(raw):
                    distance = np.linalg.norm((raw[:, :2]+raw[:, 2:4])/2 - xy, axis=1)
                    index = int(np.argmin(distance))
                    if distance[index] < 1.: confidence = float(raw[index, 5])
            points.append(dict(kind=kind, xy_full=np.asarray(xy).tolist(), confidence=confidence,
                               crop_side_x=roi[2]-roi[0], crop_side_y=roi[3]-roi[1]))
    return dict(frame_key=str(obs.frame_id), image_size=[w, h], points=points,
                locator_box_xyxy=box, roi_xyxy=roi)


class Top16GeometrySolver(BaseGeometrySolver):
    def __init__(self, camera_matrix, dist_coeffs=None, *, backend=None,
                 python_executable=None, **legacy_options):
        self.K = np.asarray(camera_matrix, float)
        if self.K.shape != (3,3) or not np.all(np.isfinite(self.K)) or self.K[0,0] <= 0 or self.K[1,1] <= 0:
            raise ValueError('K must be finite 3x3 with positive focal lengths')
        if np.any(np.asarray(dist_coeffs if dist_coeffs is not None else [0.]) != 0):
            raise ValueError('Top16 requires rectified image/keypoints and K')
        if legacy_options:
            warnings.warn('Old PnP tuning options are unused by Top16', DeprecationWarning)
        self.backend = backend
        self.python_executable = python_executable
        self._owns_backend = backend is None
        self.last_result = None

    def process(self, obs):
        if self.backend is None:
            self.backend = InferenceBackend(python_executable=self.python_executable)
        record = (self.backend.last_record if self.backend.last_frame_id == obs.frame_id
                  and self.backend.last_record is not None else observation_record(obs))
        result = self.backend.request('pose', record=record, K=self.K.tolist(), diagnostics=True)
        self.last_result = result
        apply_pose(obs, result)
        obs.pose_candidates = result['prediction']['candidates']
        obs.pose_reliability = assess_pose(result['prediction'], result['diagnostics'])
        if obs.pose_candidates:
            top = next(c for c in result['diagnostics']['candidates'] if c['rank'] == 1)
            obs.unreliable_layers = {name for name, count in
                                     zip(AXIS_MAP[obs.axis], top['corner_count_per_layer']) if not count}

    def close(self):
        if self._owns_backend and self.backend is not None:
            self.backend.close()
            self.backend = None

    def __enter__(self): return self
    def __exit__(self, *args): self.close()
