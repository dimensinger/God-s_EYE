"""轻量颜色CNN运行时：只做RGB+mask缩放，不提取颜色统计特征。"""
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np

CLASSES = ['white', 'yellow', 'green', 'blue', 'red', 'orange', 'uncertain']
PREPROCESS_VERSION = 'seg-bgr128-rgb-mask-letterbox64-v1'
DEFAULT_MODEL = Path(__file__).resolve().parents[2] / 'models/color/small_color_cnn.onnx'


def prepare_patch(bgr, mask):
    """与训练PatchDataset一致；输入为最长边128px的分割后外接矩形。"""
    h, w = bgr.shape[:2]
    if h == 0 or w == 0 or mask.shape != (h, w):
        raise ValueError('invalid color patch/mask shape')
    scale = min(64 / w, 64 / h)
    nw, nh = max(1, round(w * scale)), max(1, round(h * scale))
    rgb = cv2.resize(bgr[:, :, ::-1], (nw, nh), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.
    mask = cv2.resize(mask, (nw, nh), interpolation=cv2.INTER_NEAREST).astype(np.float32) / 255.
    canvas = np.zeros((64, 64, 4), np.float32)
    x, y = (64 - nw) // 2, (64 - nh) // 2
    canvas[y:y + nh, x:x + nw, :3] = rgb
    canvas[y:y + nh, x:x + nw, 3] = mask
    return canvas.transpose(2, 0, 1).copy()


class ColorCNNRuntime:
    """常驻CPU ONNX会话，训练依赖和torch不进入D。"""
    def __init__(self, model_path=None):
        import onnxruntime as ort
        path = Path(model_path or DEFAULT_MODEL).resolve()
        if not path.is_file():
            raise FileNotFoundError(f'颜色CNN权重不存在：{path}；请导出模型或传入 --color-model')
        options = ort.SessionOptions()
        options.intra_op_num_threads = 4
        options.inter_op_num_threads = 1
        self.session = ort.InferenceSession(str(path), sess_options=options, providers=['CPUExecutionProvider'])
        metadata = self.session.get_modelmeta().custom_metadata_map
        if json.loads(metadata.get('classes', 'null')) != CLASSES or metadata.get('preprocess') != PREPROCESS_VERSION:
            raise ValueError('颜色CNN类别顺序或预处理版本不匹配，请使用export_color_cnn.py导出')
        inputs, outputs = self.session.get_inputs(), self.session.get_outputs()
        if (len(inputs) != 1 or inputs[0].name != 'patches' or inputs[0].shape[1:] != [4, 64, 64]
                or len(outputs) != 1 or outputs[0].shape[-1] != 7):
            raise ValueError('颜色CNN输入/输出契约不匹配')
        self.info = dict(path=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                         classes=CLASSES, preprocess=PREPROCESS_VERSION, provider='CPUExecutionProvider',
                         threads=4, checkpoint_sha256=metadata.get('checkpoint_sha256'))

    def predict(self, patches):
        """输入(N,4,64,64)，输出七类概率；模型uncertain索引6由D转换为7。"""
        if len(patches) == 0:
            return np.empty((0, 7), np.float32)
        x = np.ascontiguousarray(patches, dtype=np.float32)
        logits = self.session.run(None, {'patches': x})[0]
        if logits.shape != (len(x), 7) or not np.isfinite(logits).all():
            raise ValueError('颜色CNN返回了无效预测')
        exp = np.exp(logits - logits.max(axis=1, keepdims=True))
        return exp / exp.sum(axis=1, keepdims=True)
