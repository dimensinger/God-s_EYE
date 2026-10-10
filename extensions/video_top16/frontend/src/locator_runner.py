"""Frozen YOLO decode with per-shape OpenVINO CPU requests for LO experiments."""
from pathlib import Path
import importlib.util
import os
import sys
import time

for _key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[_key] = '1'
WORK = Path(__file__).resolve().parents[1]
ROOT = WORK.parent

import cv2
import numpy as np
import openvino as ov
cv2.setNumThreads(1)
_spec = importlib.util.spec_from_file_location('lo_frozen_decode', WORK / 'src/frozen_helpers.py')
E = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(E)


def preprocess(image, size=320, rect=False, stride=32):
    h, w = image.shape[:2]
    gain = min(size / h, size / w)
    nw, nh = round(w * gain), round(h * gain)
    dw, dh = size - nw, size - nh
    if rect:
        dw, dh = dw % stride, dh % stride
    left, right = round(dw / 2 - .1), round(dw / 2 + .1)
    top, bottom = round(dh / 2 - .1), round(dh / 2 + .1)
    resized = cv2.resize(image, (nw, nh), interpolation=cv2.INTER_LINEAR) if (nw, nh) != (w, h) else image
    padded = cv2.copyMakeBorder(resized, top, bottom, left, right, cv2.BORDER_CONSTANT, value=(114, 114, 114))
    tensor = np.ascontiguousarray(padded[:, :, ::-1].transpose(2, 0, 1)[None], dtype=np.float32)
    tensor *= np.float32(1 / 255)
    return tensor, dict(gain=gain, pad_left=left, pad_right=right, pad_top=top, pad_bottom=bottom,
                        original_hw=[h, w], resized_hw=[nh, nw], input_hw=list(padded.shape[:2]), rect=rect)


def _serial(value):
    if isinstance(value, (int, float, bool, str)) or value is None:
        return value
    if isinstance(value, (tuple, list)):
        return [_serial(v) for v in value]
    if isinstance(value, dict):
        return {str(k): _serial(v) for k, v in value.items()}
    return str(value)


class OVRunner:
    def __init__(self, xml, size=320, rect=False, threads=4, precision='F', allow_new_shapes=False):
        if str(threads) not in ('1', '2', '4', 'auto'):
            raise ValueError('threads must be 1, 2, 4, or auto')
        if precision not in ('F', 'I', 'M'):
            raise ValueError('precision must be F, I, or M')
        self.xml, self.size, self.rect = Path(xml), size, rect
        self.threads, self.precision = threads, precision
        self.allow_new_shapes = allow_new_shapes
        self.core, self.requests, self.compiled, self.compile_records = ov.Core(), {}, {}, []
        self.properties = {'PERFORMANCE_HINT': 'LATENCY', 'NUM_STREAMS': 1, 'INFERENCE_PRECISION_HINT': 'f32'}
        if str(threads) != 'auto':
            self.properties['INFERENCE_NUM_THREADS'] = int(threads)

    def _compile(self, shape):
        start = time.perf_counter()
        model = self.core.read_model(str(self.xml))
        model.reshape({model.input(0): list(shape)})
        compiled = self.core.compile_model(model, 'CPU', self.properties)
        self.compiled[shape] = compiled
        self.requests[shape] = compiled.create_infer_request()
        props = {}
        for name in ('INFERENCE_NUM_THREADS', 'NUM_STREAMS', 'PERFORMANCE_HINT', 'INFERENCE_PRECISION_HINT',
                     'ENABLE_CPU_PINNING', 'SCHEDULING_CORE_TYPE', 'ENABLE_HYPER_THREADING'):
            try:
                props[name] = _serial(compiled.get_property(name))
            except Exception as exc:
                props[name] = {'unsupported': str(exc)}
        types = {}
        for node in compiled.get_runtime_model().get_ordered_ops():
            try:
                info = node.get_rt_info()
                value = str(info['runtimePrecision'].value) if 'runtimePrecision' in info else 'unreported'
            except Exception:
                value = 'unreported'
            types[value] = types.get(value, 0) + 1
        import psutil
        record = dict(shape=list(shape), elapsed_ms=(time.perf_counter()-start)*1000,
                      process_rss_bytes=psutil.Process().memory_info().rss, actual_properties=props,
                      runtime_precision_counts=types)
        self.compile_records.append(record)
        return record

    def prepare(self, images):
        for image in images:
            if image is None:
                raise ValueError('unreadable image')
            tensor, _ = preprocess(image, self.size, self.rect)
            shape = tuple(tensor.shape)
            if shape not in self.requests:
                self._compile(shape)
        return self.compile_records

    def predict(self, image):
        start = time.perf_counter()
        tensor, meta = preprocess(image, self.size, self.rect)
        a = time.perf_counter()
        shape = tuple(tensor.shape)
        compilation = None
        if shape not in self.requests:
            if not self.allow_new_shapes:
                raise RuntimeError(f'unprepared shape {shape}; call prepare before timing')
            compilation = self._compile(shape)
        req = self.requests[shape]
        req.infer({0: tensor}, share_inputs=True)
        outputs = [req.get_output_tensor(i).data for i in range(len(req.model_outputs))]
        b = time.perf_counter()
        if not all(np.isfinite(v).all() for v in outputs):
            raise ValueError('non-finite model output')
        boxes, classes, scores = E.decode_detector(outputs[0], .45, .5)
        boxes, scores = boxes[classes == 0], scores[classes == 0]
        boxes = E.restore_boxes(boxes, (meta['gain'], meta['pad_left'], meta['pad_top']), image.shape[:2])
        order = np.argsort(-scores, kind='stable')
        boxes, scores = boxes[order], scores[order]
        c = time.perf_counter()
        return dict(boxes_xyxy=boxes.tolist(), scores=scores.tolist(),
                    selected_box_xyxy=boxes[0].tolist() if len(boxes) else None,
                    selected_score=float(scores[0]) if len(scores) else None,
                    all_cube_boxes=boxes.tolist(), score=float(scores[0]) if len(scores) else None,
                    transform=meta, shape=list(shape), precision=self.precision,
                    first_shape_compilation=compilation,
                    timing_ms=dict(preprocess=(a-start)*1000, network=(b-a)*1000,
                                   postprocess=(c-b)*1000, total=(c-start)*1000))
