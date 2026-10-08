"""Existing frozen locator + round4 ROI point candidate, CPU only."""
from pathlib import Path
import hashlib
import json
import time

import numpy as np

from core.perception.yolo_detector_cpu import YoloLetterboxTransform, numpy_classwise_nms
from core.perception.sparse_cube_tracker_round7 import SparseTrackPoint
from tools.evaluate_cube_cascade import predicted_rois, deduplicate_points
from tools.evaluate_cube_points_openvino import decode


ROOT = Path(__file__).resolve().parents[1]


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


class CascadePointsCPU:
    def __init__(self, threads=4):
        import openvino as ov
        contract_path = ROOT / 'artifacts/vision_cpu/cube_points_confidence_round4_candidate/candidate_contract.json'
        contract = json.loads(contract_path.read_text())
        paths = {
            'locator': ROOT / 'artifacts/vision_cpu/cube_cascade_locator_export_v1/export_manifest.json',
            'points': ROOT / 'artifacts/vision_cpu/cube_points_roi_v3_D_map_export/export_manifest.json',
        }
        if digest(paths['points']) != contract['export_manifest_sha256']:
            raise ValueError('candidate export manifest hash mismatch')
        self.thresholds = contract['thresholds']
        self.requests, self.shapes = {}, {}
        self.provenance = {'backend': 'OpenVINO CPU FP32', 'threads': threads,
                           'contract_sha256': digest(contract_path), 'models': {}}
        core = ov.Core()
        for role, path in paths.items():
            spec = json.loads(path.read_text())
            if spec['status'] != 'EXPORT_PARITY_PASS':
                raise ValueError('export parity not passed')
            if role == 'points' and spec['source_checkpoint']['sha256'] != contract['model_sha256']:
                raise ValueError('candidate checkpoint mismatch')
            graphs = {}
            for kind in ('xml', 'bin'):
                graphs[kind] = path.parent / Path(spec['openvino'][kind]).name
                if digest(graphs[kind]) != spec['openvino'][kind + '_sha256']:
                    raise ValueError('graph hash mismatch')
            compiled = core.compile_model(str(graphs['xml']), 'CPU', {
                'PERFORMANCE_HINT': 'LATENCY', 'NUM_STREAMS': 1,
                'INFERENCE_NUM_THREADS': threads, 'INFERENCE_PRECISION_HINT': 'f32'})
            if list(compiled.get_property('EXECUTION_DEVICES')) != ['CPU'] or compiled.get_property('INFERENCE_PRECISION_HINT') != ov.Type.f32:
                raise RuntimeError('CPU FP32 contract mismatch')
            self.requests[role] = compiled.create_infer_request()
            self.shapes[role] = spec['input']['shape']
            self.provenance['models'][role] = {'manifest_sha256': digest(path),
                'checkpoint_sha256': spec['source_checkpoint']['sha256'],
                'input_shape': self.shapes[role], 'classes': spec['class_names']}
        started = time.perf_counter_ns()
        for role, request in self.requests.items():
            for _ in range(10):
                request.infer({0: np.zeros(self.shapes[role], np.float32)})
        self.provenance['warmup_ms'] = (time.perf_counter_ns() - started) / 1e6
        self.provenance['warmup_iterations_per_model'] = 10

    def _infer(self, role, frame, roi=None):
        if role == 'locator':
            # Locator has its own 320 graph; leave the point adapter's frozen
            # 256 contract intact. Reuse its exact integer padding/restoration.
            h, w = frame.shape[:2]
            ih, iw = self.shapes[role][-2:]
            gain = min(ih/h, iw/w)
            nw, nh = round(w*gain), round(h*gain)
            dw, dh = (iw-nw)/2, (ih-nh)/2
            transform = YoloLetterboxTransform((h, w), (0, 0, w, h), (ih, iw), gain,
                (nw, nh), (round(dw-.1), round(dh-.1), round(dw+.1), round(dh+.1)))
        else:
            transform = YoloLetterboxTransform.create(frame.shape[:2], roi)
        tensor = transform.prepare(frame)
        request = self.requests[role]
        request.infer({0: tensor}, share_inputs=True)
        return request.get_output_tensor(0).data.copy(), transform

    def detect(self, frame, frame_index):
        started = time.perf_counter_ns()
        raw, transform = self._infer('locator', frame)
        if raw.shape != (1, 5, 2100) or not np.isfinite(raw).all():
            raise ValueError('invalid locator output')
        a = raw[0].T
        a = a[a[:, 4] > .25]
        boxes = np.concatenate((a[:, :2] - a[:, 2:4]/2, a[:, :2] + a[:, 2:4]/2), axis=1)
        keep, _ = numpy_classwise_nms(boxes, a[:, 4], np.zeros(len(a), dtype=int), iou_threshold=.7, max_det=300)
        _, full = transform.restore_boxes(boxes[keep])
        rois = predicted_rois([{'xyxy': b.tolist(), 'confidence': float(a[i, 4])}
                               for i, b in zip(keep, full)], frame.shape[:2])
        located = time.perf_counter_ns()
        points = []
        for roi in rois:
            raw, transform = self._infer('points', frame, roi['roi_xyxy'])
            predictions = decode(raw, transform, self.thresholds['reserve_threshold'])
            for p in predictions:
                p['crop_id'] = roi['crop_id']
            points.extend(predictions)
        merged = deduplicate_points(points, 2.)
        high = [p for p in merged if p['confidence'] > self.thresholds[p['kind'] + '_threshold']]
        # These IDs are detector observation IDs, never physical cube identities.
        seeds = tuple(SparseTrackPoint(f"obs:{frame_index}:{i}", tuple(p['xy_full']), p['kind'])
                      for i, p in enumerate(high[:32]))
        self.last_details = {'rois': rois, 'high_points': high, 'reserve_points': [p for p in merged if p not in high],
            'locator_with_pre_post_ms': (located-started)/1e6,
            'roi_points_with_pre_post_ms': (time.perf_counter_ns()-located)/1e6}
        return seeds
