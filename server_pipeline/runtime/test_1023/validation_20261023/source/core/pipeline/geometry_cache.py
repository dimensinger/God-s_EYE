"""版本化几何缓存；不保存颜色预测，重读必须匹配原始解码像素。"""
import hashlib
import json
from pathlib import Path
import cv2
import numpy as np
from .observation import FrameObservation
from .diagnostics import serializable

VERSION = 1
FIELDS = ('frame_id', 'source_frame_id', 'source_timestamp_s', 'cube_bbox',
          'cube_confidence', 'centers_2d', 'corners_2d', 'raw_detections',
          'refined_corners', 'rvec', 'tvec', 'axis', 'theta1_deg', 'theta2_deg',
          'unreliable_layers', 'pose_candidates', 'pose_reliability')
ARRAYS = {'centers_2d', 'corners_2d', 'raw_detections', 'refined_corners', 'rvec', 'tvec'}


def digest_file(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024*1024), b''): h.update(chunk)
    return h.hexdigest()


def image_digest(image):
    return hashlib.sha256(np.ascontiguousarray(image).tobytes()).hexdigest()


def write_json(path, data):
    path = Path(path)
    temporary = path.with_suffix(path.suffix+'.tmp')
    temporary.write_text(json.dumps(serializable(data), ensure_ascii=False, indent=2))
    temporary.replace(path)


class GeometryWriter:
    def __init__(self, directory, video, K, start_seconds=0., max_frames=0):
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=False)
        self.manifest = dict(version=VERSION, complete=False, video=str(Path(video).resolve()),
                             video_sha256=digest_file(video), K=np.asarray(K).tolist(),
                             start_seconds=start_seconds, max_frames=max_frames, records=[])
        write_json(self.directory/'manifest.json', self.manifest)

    def append(self, context, real_mask):
        obs = context.obs
        fields = {name: getattr(obs, name) for name in FIELDS}
        name = f'f{obs.frame_id:08d}'
        mask = obs.cube_mask if obs.cube_mask is not None else np.empty((0,0),np.uint8)
        np.savez_compressed(self.directory/f'{name}.npz', mask=mask)
        record = dict(observation=fields, real_mask=bool(real_mask),
                      shape=list(obs.image_bgr.shape), image_sha256=image_digest(obs.image_bgr),
                      status=context.status, reason=context.reason, timings=context.timings)
        write_json(self.directory/f'{name}.json', record)
        self.manifest['records'].append(name)

    def finish(self):
        self.manifest['complete'] = True
        write_json(self.directory/'manifest.json', self.manifest)


class GeometryCache:
    def __init__(self, directory, video=None, K=None):
        self.directory = Path(directory)
        self.manifest = json.loads((self.directory/'manifest.json').read_text())
        m = self.manifest
        if m.get('version') != VERSION or not m.get('complete'):
            raise ValueError('geometry cache incomplete or incompatible')
        if video is not None and digest_file(video) != m['video_sha256']:
            raise ValueError('geometry cache video fingerprint mismatch')
        if K is not None and not np.array_equal(np.asarray(K), np.asarray(m['K'])):
            raise ValueError('geometry cache camera mismatch')

    def records(self):
        for name in self.manifest['records']:
            record = json.loads((self.directory/f'{name}.json').read_text())
            record['name'] = name
            yield record

    def decode(self, video, reader_factory, selected=None):
        """顺序解码，核对帧标识、时间戳、尺寸及像素摘要；不随机近似定位。"""
        if selected is not None and not selected:
            return
        records = iter(self.records())
        target = next(records, None)
        reader = reader_factory(video)
        try:
            source = 0
            while target is not None:
                ok, image = reader.read()
                if not ok: raise ValueError('geometry cache frame missing on replay')
                wanted = target['observation']['source_frame_id']
                if source == wanted:
                    data = target['observation']
                    timestamp = getattr(reader, 'last_timestamp_s', None)
                    if data['source_timestamp_s'] is not None and (timestamp is None or
                            abs(timestamp-data['source_timestamp_s']) > 1e-6):
                        raise ValueError('geometry cache timestamp mismatch')
                    if list(image.shape) != target['shape'] or image_digest(image) != target['image_sha256']:
                        raise ValueError('geometry cache decoded frame mismatch')
                    if selected is None or data['frame_id'] in selected:
                        values = data.copy()
                        for key in ARRAYS:
                            if values[key] is not None: values[key] = np.asarray(values[key])
                        if values['unreliable_layers'] is not None:
                            values['unreliable_layers'] = set(values['unreliable_layers'])
                        with np.load(self.directory/f"{target['name']}.npz", allow_pickle=False) as z:
                            mask = z['mask']
                        obs = FrameObservation(image_bgr=image, image_gray=cv2.cvtColor(image,cv2.COLOR_BGR2GRAY), **values)
                        obs.cube_mask = mask if mask.size else None
                        yield obs, target
                    target = next(records, None)
                elif source > wanted:
                    raise ValueError('geometry cache source frames out of order')
                source += 1
        finally:
            reader.release()
