"""CPU-only, batch-one adapter for the shared cube heads.

No torch/Ultralytics dependency is imported by this inference module. Mask
probabilities retain their coordinate map; allocating a full-HD mask is explicit.
The mask head describes visible cube pixels, never a geometry-expanded contour.
"""
from __future__ import annotations
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
from time import perf_counter
import numpy as np
from .roi import RoiTransform, make_roi_transform
from .heatmap_decode import decode_heatmaps


@dataclass(frozen=True)
class MaskObservation:
    probability: np.ndarray
    transform: RoiTransform
    frame_id: int
    timestamp_s: float
    trained: bool

    def full_probability(self):
        if not self.trained:
            return np.full(self.transform.full_hw, np.nan, np.float32)
        return self.transform.restore_probability(self.probability)

    def metadata(self):
        return {"frame_id": self.frame_id, "timestamp_s": self.timestamp_s,
                "age_frames": 0, "age_ms": 0.0, "source": "fresh_shared_head",
                "status": "UNCALIBRATED" if self.trained else "UNTRAINED_MASK_HEAD",
                "semantics": "visible_cube_probability", "outside_roi": "unknown",
                "transform": self.transform.to_dict()}


class CubePerceptionCPU:
    def __init__(self, manifest_path, backend="openvino", threads=2, threshold=0.2):
        if backend not in ("openvino", "onnxruntime") or threads not in (1, 2, 4):
            raise ValueError("choose an explicit CPU backend and 1/2/4 threads")
        if not 0 < threshold < 1:
            raise ValueError("threshold must be in (0,1)")
        manifest_path = Path(manifest_path).resolve()
        self.manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if self.manifest.get("schema") != "cube_shared_heads_v1":
            raise ValueError("unsupported model manifest")
        self.size = int(self.manifest["input_size"])
        if self.size not in (160, 192, 256) or self.manifest["class_order"] != ["vertex", "center"]:
            raise ValueError("input/class contract mismatch")
        graph = (manifest_path.parent / self.manifest["onnx_file"]).resolve()
        if hashlib.sha256(graph.read_bytes()).hexdigest() != self.manifest["onnx_sha256"]:
            raise ValueError("graph SHA-256 differs from frozen manifest")
        self.backend, self.threads, self.threshold = backend, threads, threshold
        self.mask_trained = bool(self.manifest.get("mask_trained", False))
        if backend == "onnxruntime":
            import onnxruntime as ort
            options = ort.SessionOptions()
            options.intra_op_num_threads, options.inter_op_num_threads = threads, 1
            options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
            options.add_session_config_entry("session.intra_op.allow_spinning", "0")
            options.add_session_config_entry("session.inter_op.allow_spinning", "0")
            self.session = ort.InferenceSession(str(graph), sess_options=options, providers=["CPUExecutionProvider"])
            if self.session.get_providers() != ["CPUExecutionProvider"]:
                raise RuntimeError("unexpected inference provider")
            self.input_name = self.session.get_inputs()[0].name
            shape = self.session.get_inputs()[0].shape
            self.outputs = [item.name for item in self.session.get_outputs()]
            if self.outputs != ["heatmap", "offset", "mask"]:
                raise ValueError("output names/order mismatch")
        else:
            import openvino as ov
            self.core = ov.Core()
            self.compiled = self.core.compile_model(str(graph), "CPU", {
                "PERFORMANCE_HINT": "LATENCY", "NUM_STREAMS": 1,
                "INFERENCE_NUM_THREADS": threads, "INFERENCE_PRECISION_HINT": "f32"})
            if list(self.compiled.get_property("EXECUTION_DEVICES")) != ["CPU"]:
                raise RuntimeError("unexpected OpenVINO device")
            self.request = self.compiled.create_infer_request()
            shape = list(self.compiled.input(0).shape)
        if list(shape) != [1, 3, self.size, self.size]:
            raise ValueError("graph must be static, batch-one RGB")

    def infer(self, image, *, frame_id: int, timestamp_s: float, roi_xyxy=None,
              materialize_mask=False):
        if not isinstance(frame_id, (int, np.integer)) or not np.isfinite(timestamp_s):
            raise ValueError("frame id and timestamp must be explicit and finite")
        start = perf_counter()
        transform = make_roi_transform(image.shape[:2], (self.size, self.size), roi_xyxy)
        tensor = transform.prepare(image)[None]
        preprocessed = perf_counter()
        if self.backend == "onnxruntime":
            values = self.session.run(self.outputs, {self.input_name: tensor})
        else:
            self.request.infer({self.compiled.input(0): tensor}, share_inputs=True)
            # The request owns its output memory, so decode/copy before reuse.
            values = [self.request.get_output_tensor(i).data for i in range(3)]
        network_done = perf_counter()
        expected = [(1, channels, self.size//2, self.size//2) for channels in (2, 4, 1)]
        if [tuple(value.shape) for value in values] != expected:
            raise RuntimeError("unexpected head shape")
        decoded = decode_heatmaps(values[0][0], values[1][0], transform,
                                  threshold=self.threshold, frame_id=frame_id)
        # A regressed offset cannot manufacture a point outside actual evidence.
        x0, y0, x1, y1 = transform.crop_xyxy
        retained, invalid = [], []
        for point in decoded["candidates"]:
            x, y = point["xy_full"]
            (retained if x0 <= x < x1 and y0 <= y < y1 else invalid).append(point)
        decoded["candidates"] = retained
        decoded["outside_roi_rejected"] = len(invalid)
        mask_logits = values[2][0, 0]
        if not np.isfinite(mask_logits).all():
            raise RuntimeError("nonfinite mask output")
        probability = (1/(1+np.exp(-np.clip(mask_logits, -60, 60)))).astype(np.float32)
        observation = MaskObservation(probability, transform, int(frame_id), float(timestamp_s), self.mask_trained)
        full_mask = observation.full_probability() if materialize_mask else None
        done = perf_counter()
        return {**decoded, "frame_id": int(frame_id), "timestamp_s": float(timestamp_s),
                "observation_status": "CANDIDATE_OVERFLOW" if any(decoded["overflow"].values()) else "UNCALIBRATED",
                "source": "fresh", "mask": observation, "full_mask_probability": full_mask,
                "transform": transform.to_dict(), "backend": self.backend, "device": "CPU",
                "quality_status": self.manifest.get("quality_status", "UNVERIFIED"),
                "timing_ms": {"preprocess": (preprocessed-start)*1000,
                              "network": (network_done-preprocessed)*1000,
                              "decode_and_mask": (done-network_done)*1000,
                              "fresh_total": (done-start)*1000}}
