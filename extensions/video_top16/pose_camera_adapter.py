"""Normalize pixel scale while retaining the full native camera field of view."""
from copy import deepcopy
from time import perf_counter
import numpy as np

COORDINATE_VERSION = 'native_viewport_v1'


def prepare_observation(observation):
    if observation.get('coordinate_space') == 'legacy_reference_pixels':
        raise ValueError('Legacy pixels lost the native viewport; rebuild using native_observation().')
    K = np.asarray(observation['K'], dtype=float)
    size = np.asarray(observation['image_size'], dtype=float)
    if (K.shape != (3, 3) or not np.isfinite(K).all() or
            K[0, 0] <= 0 or K[1, 1] <= 0 or
            not np.allclose(K[2], [0, 0, 1], atol=1e-12, rtol=0) or
            abs(K[0, 1]) > 1e-12 or abs(K[1, 0]) > 1e-12 or
            size.shape != (2,) or not np.isfinite(size).all() or np.any(size <= 0)):
        raise ValueError('Expected positive image dimensions and a zero-skew pinhole camera')
    distortion = np.asarray(observation.get('distortion_coefficients', []), float)
    if not np.isfinite(distortion).all() or np.any(distortion != 0):
        raise ValueError('Rectify the input before pose inference')
    space = observation.get('coordinate_space')
    if space not in (None, 'native_pixels', COORDINATE_VERSION):
        raise ValueError(f'Unknown coordinate space: {space}')
    if space == COORDINATE_VERSION and not np.array_equal(np.diag(K)[:2], [1920.,1920.]):
        raise ValueError('Prepared observation has an inconsistent focal scale')
    scale = 1920. / np.diag(K)[:2]
    out = deepcopy(observation)
    out['K'] = [[1920., 0., float(K[0, 2] * scale[0])],
                [0., 1920., float(K[1, 2] * scale[1])], [0., 0., 1.]]
    out['image_size'] = (size * scale).tolist()
    def mapped(values):
        a = np.asarray(values, float)
        if a.ndim != 1 or len(a) not in (2, 4) or not np.isfinite(a).all():
            raise ValueError('Invalid point or rectangle')
        return [float(round(float(v) / 1e-8) * 1e-8)
                for v in a * np.tile(scale, len(a)//2)]
    def point(item):
        item['xy_full'] = mapped(item['xy_full'])
        for axis, name in enumerate(('crop_side_x', 'crop_side_y')):
            if name in item:
                item[name] = float(item[name]) * scale[axis]
    for name in ('vertices_xy', 'centers_xy'):
        if name in out:
            out[name] = [mapped(xy) for xy in out[name]]
    for name in ('vertex_observations', 'center_observations'):
        for p in out.get(name, []):
            point(p)
    if out.get('observed_roi_xyxy') is not None:
        out['observed_roi_xyxy'] = mapped(out['observed_roi_xyxy'])
    for roi in out.get('observed_rois', []):
        for name in ('roi', 'box_xyxy'):
            if name in roi:
                roi[name] = mapped(roi[name])
        for points in roi.get('points', {}).values():
            for p in points:
                point(p)
    out['coordinate_space'] = COORDINATE_VERSION
    if space != COORDINATE_VERSION:
        out['camera_transform'] = dict(version=COORDINATE_VERSION,
            native_K=K.tolist(), native_image_size=size.tolist(), scale_xy=scale.tolist())
    return out


def camera_metadata(current):
    return dict(coordinate_version=COORDINATE_VERSION, solver_K=current['K'],
                solver_image_size=current['image_size'],
                camera_transform=current.get('camera_transform'))


class NativeM4:
    """Use the frozen M4 algorithm through the corrected application input."""
    def __init__(self, base):
        self.base = base

    def infer(self, observation):
        from modules.v057.composition import select_composed
        from pose_v06.composition_066 import OPTIONS
        from pose_v07.common import _short_same_starts
        start = perf_counter()
        current = prepare_observation(observation)
        ready = perf_counter()
        starts, selection = select_composed(current, self.base.context, OPTIONS, index=self.base.index)
        selected = perf_counter()
        prediction = _short_same_starts(self.base, current, starts)
        end = perf_counter()
        selection.update(camera_metadata(current))
        return prediction, selection, dict(input_ms=(ready-start)*1000,
            select_ms=(selected-ready)*1000, adjust_ms=(end-selected)*1000,
            total_ms=(end-start)*1000, output_ms=0.)
