"""原生帧协议：JPEG、内参、分辨率和时间戳绑定在同一请求中。"""
from dataclasses import dataclass
import threading
import time
import math
import uuid
import cv2
import numpy as np

@dataclass(frozen=True)
class NativeFrame:
    jpeg: bytes
    image: np.ndarray
    K: np.ndarray
    metadata: dict
    received: float


def decode_frame(jpeg, metadata):
    """拒绝缺失/不一致的标定数据，绝不从视场角补齐原生帧。"""
    if not isinstance(metadata,dict) or metadata.get('version')!=1:
        raise ValueError('不支持的原生帧协议')
    if metadata.get('intrinsics_source')!='avfoundation_sample_buffer':
        raise ValueError('需要逐帧AVFoundation内参')
    if metadata.get('rotation_degrees')!=0 or metadata.get('mirrored') is not False:
        raise ValueError('原生帧必须保持采集坐标，不允许旋转或镜像')
    try: uuid.UUID(metadata['session_id'])
    except (ValueError,KeyError,TypeError,AttributeError): raise ValueError('无效采集会话')
    seq=metadata.get('sequence')
    if type(seq) is not int or seq<0: raise ValueError('无效帧序号')
    timestamp=metadata.get('timestamp_s')
    if type(timestamp) not in (int,float) or not math.isfinite(timestamp) or timestamp<0:
        raise ValueError('无效采集时间戳')
    w,h=metadata.get('width'),metadata.get('height')
    if type(w) is not int or type(h) is not int or not 16<=w<=1920 or not 16<=h<=1920:
        raise ValueError('无效分辨率')
    K=np.asarray(metadata.get('K'),dtype=float)
    if K.shape!=(3,3) or not np.isfinite(K).all() or not np.allclose(K[2],[0,0,1],atol=1e-6):
        raise ValueError('无效内参矩阵')
    if K[0,0]<=0 or K[1,1]<=0 or not 0<=K[0,2]<=w or not 0<=K[1,2]<=h or abs(K[0,1])+abs(K[1,0])>1e-5:
        raise ValueError('内参与图像坐标不符')
    zoom=metadata.get('zoom')
    if type(zoom) not in (int,float) or not math.isfinite(zoom) or not 1<=zoom<=20:
        raise ValueError('无效变焦')
    if not isinstance(metadata.get('lens_id'),str) or not 0<len(metadata['lens_id'])<=128:
        raise ValueError('无效镜头标识')
    if type(metadata.get('geometric_distortion_corrected')) is not bool:
        raise ValueError('缺少畸变处理状态')
    image=cv2.imdecode(np.frombuffer(jpeg,np.uint8),cv2.IMREAD_COLOR)
    if image is None or image.shape[:2]!=(h,w):raise ValueError('JPEG尺寸与内参参考尺寸不一致')
    return NativeFrame(jpeg,image,K,dict(metadata),time.monotonic())


class NativeFrames:
    """只保留最新帧，拒绝乱序和会话混用，不持久化图像。"""
    def __init__(self):
        self.lock=threading.Lock();self.latest=None;self.session=None
        self.last_sequence=-1;self.last_timestamp=-1
    def reset(self):
        with self.lock:
            self.latest=None;self.session=None;self.last_sequence=-1;self.last_timestamp=-1
    def push(self,frame):
        with self.lock:
            m=frame.metadata
            if self.session is not None and self.session!=m['session_id']:
                raise ValueError('另一个采集会话已连接，请在网页重新配对')
            if m['sequence']<=self.last_sequence or m['timestamp_s']<=self.last_timestamp:
                raise ValueError('丢弃重复或乱序帧')
            self.session=m['session_id'];self.last_sequence=m['sequence'];self.last_timestamp=m['timestamp_s'];self.latest=frame
    def get(self):
        with self.lock:
            if self.latest is None or time.monotonic()-self.latest.received>3:
                return None
            return self.latest
    def status(self):
        f=self.get()
        return dict(connected=f is not None, **({**f.metadata,'age_ms':round((time.monotonic()-f.received)*1000)} if f else {}))
