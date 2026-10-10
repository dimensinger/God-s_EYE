"""实验脚本的兼容导出；生产入口和实现均位于core。"""
from core.shared.inference_backend import InferenceBackend as Backend
from core.module_a_detection.detector import KeypointDetector, apply_detection
from core.module_c_pose.pose_output import apply_pose
from core.module_c_pose.top16_solver import Top16GeometrySolver

class VideoTop16Detector(KeypointDetector):
    """保留实验调用签名，推理仍使用core中的生产A。"""
    def __init__(self, backend):
        super().__init__(backend=backend)


class VideoTop16GeometrySolver(Top16GeometrySolver):
    """保留实验调用签名，行为统一为带可靠性门控的生产C。"""
    def __init__(self, backend, camera_matrix, dist_coeffs=None):
        super().__init__(camera_matrix, dist_coeffs, backend=backend)
