"""Isolated context-B experiment adapter; does not modify repository files.

Geometry/gates are unchanged. B local RGB is region-mask-cleared BEFORE max128
resize, following its training contract. Global RGB uses exact current detector-padded record ROI.
This is a color-MODULE comparison, not an ONNX weight-only substitution.
Global training ROI policies are mixed; this uses the existing current detector ROI.
"""
from pathlib import Path
import hashlib
import importlib.util
import inspect
import textwrap
import cv2
import numpy as np
import torch

WORKSPACE = Path(__file__).resolve().parents[3].parent / 'diagnosis_20261023'
DEFAULT_CHECKPOINT = WORKSPACE / 'GodsEye_B_seed42/best.pt'
EXPECTED_SHA256 = 'cd984f15c3740563c6b4173fc1568a62b4e5e78c90b22a1b7b2e4532eea260ac'
REFERENCE = WORKSPACE / 'GodsEye_B_seed42'

def _module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module

class ContextPredictor:
    def __init__(self, checkpoint=DEFAULT_CHECKPOINT, audit_callback=None):
        path = Path(checkpoint)
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if digest != EXPECTED_SHA256:
            raise ValueError('Candidate differs from preselected video_balanced_seed42')
        models = _module('_color_ab_context_models', REFERENCE / 'context_models.py')
        self.preprocess = _module('_color_ab_inference_preprocess', REFERENCE / 'inference_preprocess.py')
        ck = torch.load(path, map_location='cpu', weights_only=True)
        if ck.get('variant', 'B') != 'B':
            raise ValueError('Expected context model B')
        if ck.get('classes', models.CLASSES) != models.CLASSES:
            raise ValueError('Class order mismatch')
        self.model = models.ContextColorNet('B').eval()
        self.model.load_state_dict(ck['state_dict'], strict=True)
        self.audit_callback = audit_callback
        self.global_rgb = None
        self.last_probabilities = None
        self.info = dict(sha256=digest, candidate='video_balanced_seed42',
            preselection='first preregistered seed, before target-video inference',
            classes=models.CLASSES, provider='torch_cpu', variant='B',
            local_preprocess='reference local_tensor: native region-mask-clear then max128 then letterbox64',
            global_preprocess='reference global_tensor; exact supplied current detector record roi_xyxy clipped; RGB96 letterbox',
            local_training_boundary='B clears RGB outside polygon-intersection-region mask; baseline clears only cube segmentation. Thus this is module plus required preprocessing, not weight-only A/B.',
            no_uncertain_threshold_tuning=True)

    def set_observation(self, obs):
        if obs.cube_bbox is None:
            raise ValueError('Context B requires the shared detector bbox')
        ih, iw = obs.image_bgr.shape[:2]
        supplied = getattr(obs, 'context_color_roi_xyxy', None)
        if supplied is None or len(supplied) != 4:
            raise ValueError('Set obs.context_color_roi_xyxy from exact detector record roi_xyxy')
        x0, y0, x1, y1 = map(int, supplied)
        roi = [max(0,x0), max(0,y0), min(iw,x1), min(ih,y1)]
        if roi[2] <= roi[0] or roi[3] <= roi[1]:
            raise ValueError('Empty global context bbox')
        self.global_rgb, _ = self.preprocess.global_tensor(obs.image_bgr[:, :, ::-1], roi)
        self.frame_audit = dict(frame_id=getattr(obs, 'frame_id', None),
                               global_roi_xyxy=roi,
                               global_tensor_sha256=hashlib.sha256(self.global_rgb.tobytes()).hexdigest())

    def predict(self, patches):
        pending = getattr(self, '_pending_observation', None)
        if pending is not None:
            self.set_observation(pending)
            self._pending_observation = None
        if self.global_rgb is None:
            raise RuntimeError('set_observation must precede prediction')
        x = np.ascontiguousarray(patches, dtype=np.float32)
        if x.ndim != 4 or x.shape[1:] != (4, 64, 64):
            raise ValueError('Context B local tensor contract mismatch')
        if not len(x):
            return np.empty((0, 7), dtype=np.float32)
        with torch.inference_mode():
            logits = self.model(torch.from_numpy(x),
                torch.from_numpy(self.global_rgb[None].copy()),
                torch.zeros(len(x), dtype=torch.long),
                torch.zeros((len(x), 4), dtype=torch.float32))
            probabilities = logits.softmax(1).numpy()
        if probabilities.shape != (len(x), 7) or not np.isfinite(probabilities).all():
            raise ValueError('Invalid context B output')
        if self.audit_callback:
            self.audit_callback(dict(self.frame_audit, patches=len(x),
                local_tensor_sha256=hashlib.sha256(x.tobytes()).hexdigest(),
                probabilities_sha256=hashlib.sha256(probabilities.tobytes()).hexdigest()))
        self.last_probabilities = probabilities.copy()
        return probabilities


def make_synthesizer(K, checkpoint=DEFAULT_CHECKPOINT, audit_callback=None, *, predictor=None):
    """Call after inserting the unchanged repository root on sys.path.
    Wrap the result with the existing AngleGridSynthesizer exactly as baseline.
    All geometry, gate, capacity/center rules, sigma and bitboard stay inherited.
    """
    import core.module_d_state.cnn_synthesizer as original
    predictor = predictor if predictor is not None else ContextPredictor(checkpoint, audit_callback)
    def native_crop_with_identical_gates(image, cube_mask, polygon, cube_bbox):
        gate = original.crop_facelet(image, cube_mask, polygon, cube_bbox)
        if gate is None:
            return None
        ih, iw = image.shape[:2]
        poly = np.int32(polygon)
        x, y, w, h = cv2.boundingRect(poly)
        x0, y0, x1, y1 = max(0,x), max(0,y), min(iw,x+w), min(ih,y+h)
        seg = cube_mask[y0:y1,x0:x1]
        pm = np.zeros(seg.shape, np.uint8)
        cv2.fillPoly(pm, [poly-[x0,y0]], 255)
        valid = cv2.bitwise_and(pm, seg)
        # Native pixels, BEFORE resize. B preprocessing masks then resizes.
        return image[y0:y1,x0:x1], valid, gate[2]
    def b_prepare_patch(bgr, mask):
        return predictor.preprocess.local_tensor(bgr[:,:,::-1], mask)
    # Execute an exact copy of the production process body with only two local
    # preprocessing bindings changed. Original module globals remain untouched.
    namespace = dict(vars(original))
    namespace.update(crop_facelet=native_crop_with_identical_gates,
                     prepare_patch=b_prepare_patch)
    process_source = textwrap.dedent(inspect.getsource(original.CNNSynthesizer.process))
    exec(compile(process_source, '<isolated-context-B-process>', 'exec'), namespace)
    process_body = namespace['process']
    predictor.info['production_process_source_sha256'] = hashlib.sha256(process_source.encode()).hexdigest()
    class ContextSynthesizer(original.CNNSynthesizer):
        def process(self, obs):
            # Preserve original early returns and no-patch paths. Global context
            # is required only if original process actually invokes prediction.
            self.predictor._pending_observation = obs
            return process_body(self, obs)
    result = ContextSynthesizer(K, predictor=predictor)
    result._native_crop_with_identical_gates = native_crop_with_identical_gates
    result._b_prepare_patch = b_prepare_patch
    return result
