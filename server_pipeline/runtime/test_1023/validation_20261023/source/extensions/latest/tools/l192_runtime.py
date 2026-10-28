from __future__ import annotations
from pathlib import Path
import cv2
import numpy as np

def letterbox(image: np.ndarray, size: int):
    ih = iw = size
    h, w = image.shape[:2]
    gain = min(ih / h, iw / w)
    nw, nh = round(w * gain), round(h * gain)
    resized = cv2.resize(image, (nw, nh), interpolation=cv2.INTER_LINEAR) if (nw, nh) != (w, h) else image
    dw, dh = (iw - nw) / 2, (ih - nh) / 2
    left, right = round(dw - 0.1), round(dw + 0.1)
    top, bottom = round(dh - 0.1), round(dh + 0.1)
    padded = cv2.copyMakeBorder(resized, top, bottom, left, right, cv2.BORDER_CONSTANT, value=(114, 114, 114))
    if padded.shape[:2] != (ih, iw):
        raise RuntimeError("letterbox shape mismatch")
    tensor = np.ascontiguousarray(padded[:, :, ::-1].transpose(2, 0, 1), dtype=np.float32)
    tensor *= np.float32(1 / 255)
    return tensor[None], (gain, left, top)

def crop_resize(frame, low, high, size):
    """tools/prepare_aligned_roi_dataset.crop_resize byte-for-byte semantics."""
    h, w = frame.shape[:2]
    low = np.asarray(low, np.int64)
    high = np.asarray(high, np.int64)
    crop = np.full((int(high[1] - low[1]), int(high[0] - low[0]), 3), 114, np.uint8)
    source_low = np.maximum(low, [0, 0])
    source_high = np.minimum(high, [w, h])
    target_low = source_low - low
    target_high = target_low + source_high - source_low
    if np.all(source_high > source_low):
        crop[target_low[1]:target_high[1], target_low[0]:target_high[0]] = \
            frame[source_low[1]:source_high[1], source_low[0]:source_high[0]]
    return cv2.resize(crop, (size, size), interpolation=cv2.INTER_LINEAR)

def compile_graph(core, xml: Path, threads: int):
    import openvino as ov
    compiled = core.compile_model(str(xml), "CPU", {
        "PERFORMANCE_HINT": "LATENCY", "NUM_STREAMS": 1, "ENABLE_HYPER_THREADING": True,
        "INFERENCE_NUM_THREADS": threads, "INFERENCE_PRECISION_HINT": "f32"})
    if compiled.get_property("INFERENCE_PRECISION_HINT") != ov.Type.f32:
        raise RuntimeError("OpenVINO did not honor FP32")
    return compiled, compiled.create_infer_request()

def nms_classwise(boxes, scores, classes, iou_threshold, max_det=300):
    keep_all = []
    for c in np.unique(classes):
        idx = np.where(classes == c)[0]
        order = idx[np.argsort(-scores[idx], kind="stable")]
        keep = []
        while order.size:
            i = order[0]
            keep.append(i)
            if order.size == 1:
                break
            rest = order[1:]
            xx0 = np.maximum(boxes[i, 0], boxes[rest, 0])
            yy0 = np.maximum(boxes[i, 1], boxes[rest, 1])
            xx1 = np.minimum(boxes[i, 2], boxes[rest, 2])
            yy1 = np.minimum(boxes[i, 3], boxes[rest, 3])
            inter = np.maximum(0.0, xx1 - xx0) * np.maximum(0.0, yy1 - yy0)
            area_i = max(0.0, boxes[i, 2] - boxes[i, 0]) * max(0.0, boxes[i, 3] - boxes[i, 1])
            area_r = np.maximum(0.0, boxes[rest, 2] - boxes[rest, 0]) * np.maximum(0.0, boxes[rest, 3] - boxes[rest, 1])
            union = area_i + area_r - inter
            iou = np.where(union > 0, inter / np.maximum(union, 1e-12), 0.0)
            order = rest[iou <= iou_threshold]
        keep_all.extend(keep)
    keep_all = np.asarray(sorted(keep_all), dtype=int)
    truncated = len(keep_all) > max_det
    return keep_all[:max_det], {"max_det_truncation_occurred": bool(truncated)}

def decode_l192_locator(outputs, locator_size: int, confidence: float, nms_iou: float):
    """Frozen L192 locator head: heatmap(1,1,48,48), offset(1,2,48,48), size(1,2,48,48).

    Same maths as tools/evaluate_aligned_roi_pipeline_cpu.predict_boxes with
    locator_format='l192' (softplus size in letterboxed pixels, then restore).
    """
    heat, offset, size = outputs
    heat = np.asarray(heat, np.float32)
    probability = sigmoid(heat[0, 0])
    peaks = (probability == cv2.dilate(probability, np.ones((3, 3), np.uint8))) & (probability >= confidence)
    ys, xs = np.where(peaks)
    if not len(ys):
        return np.zeros((0, 4)), np.zeros(0), np.zeros(0, int)
    scores = probability[ys, xs]
    order = np.argsort(-scores, kind="stable")[:32]
    ys, xs, scores = ys[order], xs[order], scores[order]
    hh, ww = probability.shape
    cx = (xs + sigmoid(np.asarray(offset)[0, 0, ys, xs])) * (locator_size / ww)
    cy = (ys + sigmoid(np.asarray(offset)[0, 1, ys, xs])) * (locator_size / hh)
    softplus = lambda x: np.log1p(np.exp(-np.abs(x))) + np.maximum(x, 0)
    bw = softplus(np.asarray(size)[0, 0, ys, xs]) * locator_size
    bh = softplus(np.asarray(size)[0, 1, ys, xs]) * locator_size
    boxes = np.column_stack((cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2))
    kept, _ = nms_classwise(boxes, scores, np.zeros(len(scores), np.int64), nms_iou, max_det=32)
    return boxes[kept], scores[kept], np.zeros(len(kept), int)

def restore_boxes(boxes, transform, image_hw):
    gain, left, top = transform
    out = np.asarray(boxes, dtype=np.float64).copy()
    if not len(out):
        return out
    out[:, [0, 2]] = (out[:, [0, 2]] - left) / gain
    out[:, [1, 3]] = (out[:, [1, 3]] - top) / gain
    h, w = image_hw
    out[:, [0, 2]] = out[:, [0, 2]].clip(0, w)
    out[:, [1, 3]] = out[:, [1, 3]].clip(0, h)
    return out


# ------------------------------------------------------------------ decoding

def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30.0, 30.0)))

def deduplicate_points(points, radius_px=2.0):
    ordered = sorted(points, key=lambda p: (-p["confidence"], p["kind"], *p["xy_full"], p["crop_id"]))
    kept = []
    for p in ordered:
        if not any(p["kind"] == q["kind"] and p["crop_id"] != q["crop_id"] and
                   np.linalg.norm(np.asarray(p["xy_full"]) - np.asarray(q["xy_full"])) <= radius_px for q in kept):
            kept.append(dict(p))
    return kept


# ------------------------------------------------------------------- scoring

def square_roi(box):
    box = np.asarray(box, dtype=float)
    if box.shape != (4,) or not np.isfinite(box).all():
        raise ValueError('Expected four finite box coordinates')
    extent = box[2:] - box[:2]
    if np.any(extent <= 0):
        raise ValueError('Box must have positive width and height')
    side = max(1, int(np.ceil(float(extent.max()) * 1.5)))
    center = (box[:2] + box[2:]) * 0.5
    low = np.floor(center - side * 0.5).astype(np.int64)
    return low, low + side

TC = TV = 0.25
def sig(x):
    return 1.0/(1.0+np.exp(-np.clip(x,-30,30)))

def decode_point(heat,off):
    p=sig(heat)
    out=[]
    ker=np.ones((3,3),np.uint8)
    for c,(kind,thr) in enumerate((("center",TC),("vertex",TV))):
        mx=cv2.dilate(p[c],ker)
        ys,xs=np.where((p[c]>=thr)&(p[c]>=mx-1e-12))
        if not len(xs):
            continue
        sc=p[c,ys,xs]
        order=np.argsort(-sc,kind="stable")[:32]
        for j in order:
            y=int(ys[j]); x=int(xs[j])
            dx=float(sig(off[c*2,y,x])); dy=float(sig(off[c*2+1,y,x]))
            out.append({
                "kind":kind,
                "confidence":float(sc[j]),
                "xy_norm":[(x+dx)/80.0,(y+dy)/80.0],
            })
    return out

class Locator:
    """Portable locator only. Construct and call on the destination computer."""
    def __init__(self, backend='openvino', model_path=None):
        self.backend = backend
        models = Path(__file__).resolve().parent / 'models'
        if backend == 'openvino':
            import openvino as ov
            self.core = ov.Core()
            self.model, self.request = compile_graph(self.core, Path(model_path) if model_path else models/'locator_fp32.xml', 4)
        elif backend == 'onnx':
            import onnxruntime as ort
            options = ort.SessionOptions(); options.intra_op_num_threads = 4; options.inter_op_num_threads = 1
            self.session = ort.InferenceSession(str(model_path or models/'locator.onnx'), sess_options=options, providers=['CPUExecutionProvider'])
        else:
            raise ValueError('backend must be openvino or onnx')

    def predict(self, frame):
        tensor, transform = letterbox(frame, 192)
        if self.backend == 'openvino':
            self.request.infer({0: tensor}, share_inputs=True)
            outputs = [self.request.get_output_tensor(i).data.copy() for i in range(3)]
        else:
            outputs = self.session.run(['heatmap','offset','size'], {'image':tensor})
        boxes, scores, _ = decode_l192_locator(outputs, 192, 0.45, 0.50)
        boxes = restore_boxes(boxes, transform, frame.shape[:2])
        order = np.argsort(-scores, kind='stable')[:16]
        return boxes[order], scores[order]
