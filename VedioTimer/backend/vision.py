"""实时检查适配器：不读取打乱目标，只输出实测颜色及标准位置。"""
import itertools
from pathlib import Path
import numpy as np
import cv2
from core.shared.cube_model import BASE_POSITIONS, FACE_NORMALS

ROOT = Path(__file__).resolve().parents[2]
FACE_COLORS = [0, 4, 2, 1, 5, 3]  # URFDLB
NORMALS = np.array([FACE_NORMALS[f] for f in 'URFDLB'])
STANDARD_POSITIONS = BASE_POSITIONS.copy()
STANDARD_POSITIONS[27:36] = BASE_POSITIONS[27:36].reshape(3,3,3)[::-1].reshape(9,3)
ROTATIONS = []
for perm in itertools.permutations(range(3)):
    for signs in itertools.product((-1,1), repeat=3):
        rotation = np.eye(3)[list(perm)] * np.array(signs)[:,None]
        if np.linalg.det(rotation) > .5:
            ROTATIONS.append(rotation)


def mapping_for_rotation(rotation):
    """body→标准，旋转面中心及面内位置，兼容标准D面行序。"""
    points = BASE_POSITIONS @ rotation.T
    distances = np.linalg.norm(points[:,None,:]-STANDARD_POSITIONS[None,:,:],axis=2)
    mapping = distances.argmin(axis=1)
    if distances[np.arange(54),mapping].max() > 1e-6 or len(set(mapping)) != 54:
        raise ValueError('无效的魔方旋转')
    return mapping


def align_measurements(obs, threshold=.35):
    """仅从有像素支持的可见中心确定方向，不向目标颜色借用证据。"""
    if any(getattr(obs,k,None) is None for k in ('colors_array','facelet_vis_mask','facelet_confidences','facelet_sample_pixels')):
        return [], '颜色证据不完整'
    colors = np.asarray(obs.colors_array)
    valid = np.asarray(obs.facelet_vis_mask,dtype=bool) & np.isfinite(obs.facelet_confidences) & (np.asarray(obs.facelet_confidences)>=threshold) & (colors>=0) & (colors<6)
    valid &= np.array([p is not None and len(p)>=12 for p in obs.facelet_sample_pixels])
    centers = [f for f in range(6) if valid[f*9+4]]
    matches = []
    for rotation in ROTATIONS:
        if all(FACE_COLORS[int(np.argmax(NORMALS @ (rotation @ NORMALS[f])))] == colors[f*9+4] for f in centers):
            matches.append(rotation)
    if len(matches) != 1:
        return [], '请同时展示两个相邻面的中心，稍作停留'
    mapping = mapping_for_rotation(matches[0])
    return [dict(index=int(mapping[i]),color=int(colors[i]),confidence=float(obs.facelet_confidences[i])) for i in np.where(valid)[0]], ''


class Vision:
    """模型常驻；请求串行，明确拒绝缺失分割和不可靠姿态。"""
    def __init__(self):
        self.backend = self.detector = self.segmenter = None
        self.frame_id = 0

    def close(self):
        if self.backend: self.backend.close()

    def process(self, image, fov=None, *, camera_K=None):
        from core.shared.inference_backend import InferenceBackend
        from core.module_a_detection import KeypointDetector
        from core.module_b_segmentation.segmenter_hand import YOLOCubeSegmenter
        from core.module_c_pose.top16_solver import Top16GeometrySolver
        from core.module_d_state.bitboard_synthesizer import BitboardSynthesizer
        from core.pipeline.observation import FrameObservation
        from core.pipeline.preprocess import corner_rms
        if self.backend is None:
            self.backend = InferenceBackend()
            self.detector = KeypointDetector(backend=self.backend)
        if self.segmenter is None:
            self.segmenter = YOLOCubeSegmenter(str(ROOT/'models/segmentation/seg_best_edition3.pt'),conf_threshold=.1)
        h,w = image.shape[:2]
        if camera_K is not None:
            K = np.asarray(camera_K,dtype=float).copy()
            if K.shape!=(3,3) or not np.isfinite(K).all() or K[0,0]<=0 or K[1,1]<=0:
                raise ValueError('无效相机内参')
        else:
            if fov is None: raise ValueError('缺少相机内参')
            focal = w / (2*np.tan(np.deg2rad(fov)/2))
            K = np.array([[focal,0,w/2],[0,focal,h/2],[0,0,1.]])
        self.frame_id += 1
        obs = FrameObservation(self.frame_id,image,cv2.cvtColor(image,cv2.COLOR_BGR2GRAY))
        self.detector.process(obs)
        if obs.cube_bbox is None: return dict(samples=[],reason='未检测到魔方')
        self.segmenter.process(obs)
        if obs.cube_mask is None or not np.any(obs.cube_mask): return dict(samples=[],reason='未得到有效魔方分割')
        Top16GeometrySolver(K,backend=self.backend).process(obs)
        if not (obs.pose_reliability or {}).get('reliable',False):
            return dict(samples=[],reason='姿态未通过可靠性检查，请放慢转动',detail=(obs.pose_reliability or {}).get('reason'))
        if max(abs(obs.theta1_deg or 0),abs(obs.theta2_deg or 0)) > 5:
            return dict(samples=[],reason='请将各层对齐；检查时仅整体转动魔方',reset=True)
        rms = corner_rms(obs,K)
        if rms is None or not np.isfinite(rms) or rms>=25:
            return dict(samples=[],reason='角点重投影误差过大，请调整持握或相机视角')
        BitboardSynthesizer(K,color_stats_path=str(ROOT/'test/module_d_state/development/color_analysis/mahal_params.json')).process(obs)
        samples, reason = align_measurements(obs)
        return dict(samples=samples,reason=reason,frame_id=self.frame_id,corner_rms=rms)
