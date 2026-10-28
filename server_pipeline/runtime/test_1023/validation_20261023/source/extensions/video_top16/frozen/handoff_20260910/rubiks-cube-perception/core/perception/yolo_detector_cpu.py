"""Fixed-shape YOLO point detection on CPU without PyTorch or Ultralytics.

This adapter preserves the integer letterbox, three-class argmax, classwise
NMS, and box restore semantics used by the frozen Ultralytics detector export.
The cube class remains part of those semantics and is returned separately as
diagnostic evidence.  Only center and vertex detections become point
candidates.  Detector confidence is never interpreted as position variance.

The NumPy NMS uses float64 box arithmetic and stable input-order tie breaking.
Ultralytics' reference path uses float32 NMS arithmetic and does not promise
the same tie order on every backend.  Consequently the implementation is not
claimed bitwise equivalent for score ties or IoUs near the threshold; the
fixed-reference parity artifact only establishes agreement on its ten inputs.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
from time import perf_counter, time

import numpy as np


INPUT_SHAPE = (1, 3, 256, 256)
RAW_OUTPUT_SHAPE = (1, 7, 5440)
RAW_CLASS_ORDER = ("cube", "center", "vertex")
POINT_CLASS_ORDER = ("vertex", "center")
CONFIDENCE_THRESHOLD = 0.25
NMS_IOU_THRESHOLD = 0.7
MAX_NMS = 30000
MAX_DETECTIONS = 300
PADDING_VALUE = 114


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _require_sha256(value, label):
    if (not isinstance(value, str) or len(value) != 64
            or any(character not in "0123456789abcdef" for character in value)):
        raise ValueError(f"{label} must be lowercase SHA-256 hex")


def validate_yolo_detector_manifest(value):
    """Validate and return a defensive copy of the frozen runtime contract."""
    if not isinstance(value, dict):
        raise ValueError("detector manifest must be an object")
    manifest = json.loads(json.dumps(value))
    if manifest.get("schema") != "yolo-point-detector-cpu-v1":
        raise ValueError("unsupported detector manifest schema")
    model = manifest.get("model", {})
    if (model.get("role") not in ("INTERIM", "LEGACY")
            or not isinstance(model.get("quality_status"), str)
            or model.get("quality_status") in ("", "ACCEPTED", "PASSED")):
        raise ValueError("model role and unaccepted quality status must be explicit")
    tensor_input = manifest.get("input", {})
    if (tensor_input.get("name") != "images"
            or tensor_input.get("shape") != list(INPUT_SHAPE)
            or tensor_input.get("dtype") != "float32"
            or tensor_input.get("layout") != "NCHW"
            or tensor_input.get("color") != "RGB"):
        raise ValueError("input must be static batch-one 256px RGB FP32 NCHW")
    raw = manifest.get("raw_output", {})
    if (raw.get("name") != "output0"
            or raw.get("shape") != list(RAW_OUTPUT_SHAPE)
            or raw.get("dtype") != "float32"
            or raw.get("class_order") != list(RAW_CLASS_ORDER)
            or raw.get("nms_in_graph") is not False):
        raise ValueError("raw output must be the frozen 7-channel three-class graph")
    point = manifest.get("point_output", {})
    if (point.get("class_order") != list(POINT_CLASS_ORDER)
            or point.get("coordinate") != "original_image_box_center"
            or point.get("confidence_semantics")
            != "detector_class_score_not_position_variance"):
        raise ValueError("point candidate contract mismatch")
    preprocess = manifest.get("preprocess", {})
    if (preprocess.get("letterbox") != "ultralytics_integer_round_centered"
            or preprocess.get("resize_interpolation") != "cv2.INTER_LINEAR"
            or preprocess.get("padding_value") != PADDING_VALUE
            or preprocess.get("rect") is not False
            or preprocess.get("scaleup") is not True):
        raise ValueError("preprocess contract mismatch")
    postprocess = manifest.get("postprocess", {})
    expected_postprocess = {
        "confidence_threshold": CONFIDENCE_THRESHOLD,
        "iou_threshold": NMS_IOU_THRESHOLD,
        "max_nms": MAX_NMS,
        "max_det": MAX_DETECTIONS,
        "multi_label": False,
        "agnostic_nms": False,
        "argmax_class_order": list(RAW_CLASS_ORDER),
        "cube_handling": "retain_through_argmax_nms_then_emit_diagnostics",
    }
    if postprocess != expected_postprocess:
        raise ValueError("postprocess contract mismatch")
    graphs = manifest.get("graphs", {})
    if set(graphs) != {"onnxruntime", "openvino"}:
        raise ValueError("manifest must bind the two explicit CPU graph choices")
    for backend, required in (
        ("onnxruntime", ("file", "sha256")),
        ("openvino", ("xml_file", "xml_sha256", "bin_file", "bin_sha256")),
    ):
        record = graphs.get(backend, {})
        if any(not isinstance(record.get(key), str) or not record[key] for key in required):
            raise ValueError(f"incomplete {backend} graph record")
        for key in required:
            if key.endswith("sha256"):
                _require_sha256(record[key], f"{backend}.{key}")
    return manifest


def _integer_roi(full_hw, roi_xyxy=None):
    height, width = map(int, full_hw)
    if height <= 0 or width <= 0:
        raise ValueError("image dimensions must be positive")
    if roi_xyxy is None:
        return 0, 0, width, height
    roi = np.asarray(roi_xyxy, dtype=np.float64)
    if roi.shape != (4,) or not np.isfinite(roi).all():
        raise ValueError("ROI must contain four finite coordinates")
    x0 = max(0, math.floor(float(roi[0])))
    y0 = max(0, math.floor(float(roi[1])))
    x1 = min(width, math.ceil(float(roi[2])))
    y1 = min(height, math.ceil(float(roi[3])))
    if x1 <= x0 or y1 <= y0:
        raise ValueError("ROI has no image intersection")
    return x0, y0, x1, y1


@dataclass(frozen=True)
class YoloLetterboxTransform:
    """Ultralytics integer letterbox and edge-coordinate box restore."""

    full_hw: tuple[int, int]
    crop_xyxy: tuple[int, int, int, int]
    input_hw: tuple[int, int]
    gain: float
    new_unpad_wh: tuple[int, int]
    padding_ltrb: tuple[int, int, int, int]

    @classmethod
    def create(cls, full_hw, roi_xyxy=None, input_hw=(256, 256)):
        height, width = map(int, full_hw)
        input_height, input_width = map(int, input_hw)
        if (input_height, input_width) != INPUT_SHAPE[2:]:
            raise ValueError("this export only accepts fixed 256x256 input")
        crop = _integer_roi((height, width), roi_xyxy)
        crop_width, crop_height = crop[2] - crop[0], crop[3] - crop[1]
        gain = min(input_height / crop_height, input_width / crop_width)
        new_width = round(crop_width * gain)
        new_height = round(crop_height * gain)
        half_width = (input_width - new_width) / 2
        half_height = (input_height - new_height) / 2
        left, right = round(half_width - 0.1), round(half_width + 0.1)
        top, bottom = round(half_height - 0.1), round(half_height + 0.1)
        if new_width + left + right != input_width or new_height + top + bottom != input_height:
            raise RuntimeError("integer letterbox dimensions do not close")
        return cls(
            (height, width), crop, (input_height, input_width), float(gain),
            (new_width, new_height), (left, top, right, bottom),
        )

    @property
    def crop_hw(self):
        x0, y0, x1, y1 = self.crop_xyxy
        return y1 - y0, x1 - x0

    def prepare(self, image):
        import cv2

        if (not isinstance(image, np.ndarray) or image.dtype != np.uint8
                or image.ndim != 3 or image.shape[2] != 3
                or tuple(image.shape[:2]) != self.full_hw):
            raise ValueError("expected the declared original uint8 HWC BGR image")
        x0, y0, x1, y1 = self.crop_xyxy
        crop = image[y0:y1, x0:x1]
        new_width, new_height = self.new_unpad_wh
        if (crop.shape[1], crop.shape[0]) != (new_width, new_height):
            crop = cv2.resize(
                crop, (new_width, new_height), interpolation=cv2.INTER_LINEAR
            )
        left, top, right, bottom = self.padding_ltrb
        padded = cv2.copyMakeBorder(
            crop, top, bottom, left, right, cv2.BORDER_CONSTANT,
            value=(PADDING_VALUE, PADDING_VALUE, PADDING_VALUE),
        )
        if tuple(padded.shape) != (self.input_hw[0], self.input_hw[1], 3):
            raise RuntimeError("unexpected letterbox result shape")
        tensor = np.ascontiguousarray(
            padded[:, :, ::-1].transpose(2, 0, 1), dtype=np.float32
        )
        tensor *= np.float32(1 / 255)
        return tensor[None]

    def restore_boxes(self, boxes_xyxy):
        boxes = np.asarray(boxes_xyxy, dtype=np.float64)
        if boxes.ndim != 2 or boxes.shape[1:] != (4,) or not np.isfinite(boxes).all():
            raise ValueError("boxes must be a finite Nx4 array")
        restored_crop = boxes.copy()
        left, top, _, _ = self.padding_ltrb
        restored_crop[:, [0, 2]] = (restored_crop[:, [0, 2]] - left) / self.gain
        restored_crop[:, [1, 3]] = (restored_crop[:, [1, 3]] - top) / self.gain
        crop_height, crop_width = self.crop_hw
        restored_crop[:, [0, 2]] = restored_crop[:, [0, 2]].clip(0, crop_width)
        restored_crop[:, [1, 3]] = restored_crop[:, [1, 3]].clip(0, crop_height)
        x0, y0, _, _ = self.crop_xyxy
        restored_full = restored_crop + np.asarray([x0, y0, x0, y0])
        return restored_crop, restored_full

    def to_dict(self):
        return {
            "full_hw": list(self.full_hw),
            "crop_xyxy": list(self.crop_xyxy),
            "crop_hw": list(self.crop_hw),
            "input_hw": list(self.input_hw),
            "gain": self.gain,
            "new_unpad_wh": list(self.new_unpad_wh),
            "padding_ltrb": list(self.padding_ltrb),
            "pixel_convention": "ultralytics_box_edges_integer_letterbox",
            "resize_interpolation": "cv2.INTER_LINEAR",
        }


def _box_iou_one_to_many(box, others):
    xx1 = np.maximum(box[0], others[:, 0])
    yy1 = np.maximum(box[1], others[:, 1])
    xx2 = np.minimum(box[2], others[:, 2])
    yy2 = np.minimum(box[3], others[:, 3])
    intersection = np.maximum(0.0, xx2 - xx1) * np.maximum(0.0, yy2 - yy1)
    area = max(0.0, box[2] - box[0]) * max(0.0, box[3] - box[1])
    other_area = (
        np.maximum(0.0, others[:, 2] - others[:, 0])
        * np.maximum(0.0, others[:, 3] - others[:, 1])
    )
    union = area + other_area - intersection
    return np.divide(
        intersection, union, out=np.zeros_like(intersection), where=union > 0
    )


def numpy_classwise_nms(
    boxes_xyxy,
    scores,
    class_ids,
    *,
    iou_threshold=NMS_IOU_THRESHOLD,
    max_nms=MAX_NMS,
    max_det=MAX_DETECTIONS,
):
    """Return retained row indices using a bounded classwise NMS traversal.

    Once ``max_det`` boxes have been selected, suppression for that last box is
    completed and traversal stops.  This yields the same top ``max_det`` rows
    as a complete traversal while bounding the number of selection iterations.
    The number of additional post-NMS survivors is then unknown, so the audit
    reports a lower bound instead of fabricating an exact dropped count.
    """
    boxes = np.asarray(boxes_xyxy, dtype=np.float64)
    confidence = np.asarray(scores, dtype=np.float64)
    labels = np.asarray(class_ids)
    if (boxes.ndim != 2 or boxes.shape[1:] != (4,)
            or confidence.shape != (len(boxes),)
            or labels.shape != (len(boxes),)
            or not np.isfinite(boxes).all()
            or not np.isfinite(confidence).all()):
        raise ValueError("NMS expects finite boxes Nx4, scores N, and classes N")
    if (not np.issubdtype(labels.dtype, np.integer)
            and not np.equal(labels, np.floor(labels)).all()):
        raise ValueError("class IDs must be integers")
    labels = labels.astype(np.int64, copy=False)
    if not 0 <= iou_threshold <= 1 or max_nms < 1 or max_det < 1:
        raise ValueError("invalid NMS bounds")
    order = np.argsort(-confidence, kind="stable")
    max_nms_dropped = max(0, len(order) - max_nms)
    order = order[:max_nms]
    kept = []
    nms_suppressed_observed = 0
    nms_iteration_count = 0
    while len(order):
        selected = int(order[0])
        kept.append(selected)
        nms_iteration_count += 1
        if len(order) == 1:
            order = order[:0]
            break
        remaining = order[1:]
        same_class = labels[remaining] == labels[selected]
        suppress = np.zeros(len(remaining), dtype=bool)
        if same_class.any():
            iou = _box_iou_one_to_many(boxes[selected], boxes[remaining[same_class]])
            suppress[same_class] = iou > iou_threshold
        nms_suppressed_observed += int(suppress.sum())
        order = remaining[~suppress]
        if len(kept) >= max_det:
            break
    max_det_truncated = bool(len(kept) >= max_det and len(order))
    nms_unprocessed_count = int(len(order)) if max_det_truncated else 0
    kept = np.asarray(kept, dtype=np.int64)
    return kept, {
        "nms_input_count": int(len(boxes)),
        "max_nms_dropped_count": int(max_nms_dropped),
        "nms_iteration_count": int(nms_iteration_count),
        "nms_iteration_limit": int(max_det),
        "nms_unprocessed_count": nms_unprocessed_count,
        "nms_suppressed_count": (
            None if max_det_truncated else int(nms_suppressed_observed)
        ),
        "nms_suppressed_count_observed": int(nms_suppressed_observed),
        "nms_suppression_accounting_complete": not max_det_truncated,
        "max_det_truncation_occurred": max_det_truncated,
        "max_det_dropped_count": None if max_det_truncated else 0,
        "max_det_post_nms_dropped_count_lower_bound": (
            1 if max_det_truncated else 0
        ),
        "retained_count": int(len(kept)),
    }


def postprocess_yolo_raw(raw_output, transform):
    """Apply frozen three-class argmax/NMS, then expose point candidates."""
    raw = np.asarray(raw_output)
    if tuple(raw.shape) != RAW_OUTPUT_SHAPE:
        raise ValueError(
            f"raw detector output must have shape {RAW_OUTPUT_SHAPE}, got {raw.shape}"
        )
    if not np.issubdtype(raw.dtype, np.floating) or not np.isfinite(raw).all():
        raise ValueError("raw detector output must be finite floating point")
    rows = raw[0].T.astype(np.float64, copy=False)
    class_scores = rows[:, 4:]
    confidence = class_scores.max(axis=1)
    class_ids = class_scores.argmax(axis=1).astype(np.int64)
    above = confidence > CONFIDENCE_THRESHOLD
    selected_rows = rows[above]
    selected_scores = confidence[above]
    selected_classes = class_ids[above]
    boxes = selected_rows[:, :4].copy()
    boxes[:, 0] = selected_rows[:, 0] - selected_rows[:, 2] / 2
    boxes[:, 1] = selected_rows[:, 1] - selected_rows[:, 3] / 2
    boxes[:, 2] = selected_rows[:, 0] + selected_rows[:, 2] / 2
    boxes[:, 3] = selected_rows[:, 1] + selected_rows[:, 3] / 2
    kept, nms_audit = numpy_classwise_nms(
        boxes, selected_scores, selected_classes,
        iou_threshold=NMS_IOU_THRESHOLD, max_nms=MAX_NMS,
        max_det=MAX_DETECTIONS,
    )
    kept_boxes = boxes[kept]
    kept_scores = selected_scores[kept]
    kept_classes = selected_classes[kept]
    crop_boxes, full_boxes = transform.restore_boxes(kept_boxes)
    detections = []
    for rank, (crop_box, full_box, score, class_id) in enumerate(zip(
        crop_boxes, full_boxes, kept_scores, kept_classes
    )):
        detections.append({
            "rank": rank,
            "kind": RAW_CLASS_ORDER[int(class_id)],
            "raw_class_id": int(class_id),
            "confidence_raw": float(score),
            "box_xyxy_input": kept_boxes[rank].tolist(),
            "box_xyxy_crop": crop_box.tolist(),
            "box_xyxy_full": full_box.tolist(),
            "xy_full": ((full_box[:2] + full_box[2:]) / 2).tolist(),
        })
    before_counts = {
        name: int(np.count_nonzero(selected_classes == index))
        for index, name in enumerate(RAW_CLASS_ORDER)
    }
    after_counts = {
        name: sum(item["kind"] == name for item in detections)
        for name in RAW_CLASS_ORDER
    }
    truncation_reasons = []
    if nms_audit["max_nms_dropped_count"]:
        truncation_reasons.append("MAX_NMS")
    if nms_audit["max_det_truncation_occurred"]:
        truncation_reasons.append("MAX_DET")
    audit = {
        "raw_anchor_count": RAW_OUTPUT_SHAPE[-1],
        "confidence_threshold": CONFIDENCE_THRESHOLD,
        "confidence_prefilter_count": int(above.sum()),
        "best_class_count_before_nms": before_counts,
        "retained_class_count": after_counts,
        **nms_audit,
        "truncation_occurred": bool(truncation_reasons),
        "truncation_reasons": truncation_reasons,
        "cube_preserved_during_argmax_and_nms": True,
    }
    return detections, audit


class YoloPointDetectorCPU:
    """Explicit ORT or OpenVINO CPU runner for one frozen point detector."""

    def __init__(self, manifest_path, *, backend, threads=2):
        if backend not in ("onnxruntime", "openvino"):
            raise ValueError("backend must be explicitly onnxruntime or openvino")
        if threads != 2:
            raise ValueError("this fixed runtime contract uses exactly two CPU threads")
        manifest_path = Path(manifest_path).resolve()
        self.manifest_path = manifest_path
        self.manifest = validate_yolo_detector_manifest(
            json.loads(manifest_path.read_text(encoding="utf-8"))
        )
        self.backend = backend
        self.threads = threads
        graph_record = self.manifest["graphs"][backend]
        if backend == "onnxruntime":
            graph = (manifest_path.parent / graph_record["file"]).resolve()
            if _sha256_file(graph) != graph_record["sha256"]:
                raise ValueError("ONNX graph SHA-256 differs from manifest")
            import onnxruntime as ort

            options = ort.SessionOptions()
            options.intra_op_num_threads = threads
            options.inter_op_num_threads = 1
            options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
            options.add_session_config_entry("session.intra_op.allow_spinning", "0")
            options.add_session_config_entry("session.inter_op.allow_spinning", "0")
            self.session = ort.InferenceSession(
                str(graph), sess_options=options, providers=["CPUExecutionProvider"]
            )
            if self.session.get_providers() != ["CPUExecutionProvider"]:
                raise RuntimeError("unexpected ORT execution provider")
            inputs, outputs = self.session.get_inputs(), self.session.get_outputs()
            if (len(inputs) != 1 or inputs[0].name != self.manifest["input"]["name"]
                    or list(inputs[0].shape) != list(INPUT_SHAPE)
                    or inputs[0].type != "tensor(float)"
                    or len(outputs) != 1
                    or outputs[0].name != self.manifest["raw_output"]["name"]
                    or list(outputs[0].shape) != list(RAW_OUTPUT_SHAPE)
                    or outputs[0].type != "tensor(float)"):
                raise ValueError("ORT graph tensor metadata differs from manifest")
            self.input_handle = inputs[0].name
            self.output_handle = outputs[0].name
        else:
            xml_path = (manifest_path.parent / graph_record["xml_file"]).resolve()
            bin_path = (manifest_path.parent / graph_record["bin_file"]).resolve()
            if (_sha256_file(xml_path) != graph_record["xml_sha256"]
                    or _sha256_file(bin_path) != graph_record["bin_sha256"]):
                raise ValueError("OpenVINO graph SHA-256 differs from manifest")
            import openvino as ov

            self.core = ov.Core()
            self.compiled = self.core.compile_model(str(xml_path), "CPU", {
                "PERFORMANCE_HINT": "LATENCY",
                "NUM_STREAMS": 1,
                "INFERENCE_NUM_THREADS": threads,
                "INFERENCE_PRECISION_HINT": "f32",
            })
            if list(self.compiled.get_property("EXECUTION_DEVICES")) != ["CPU"]:
                raise RuntimeError("unexpected OpenVINO execution device")
            if (list(self.compiled.input(0).shape) != list(INPUT_SHAPE)
                    or self.compiled.input(0).element_type.get_type_name() != "f32"
                    or list(self.compiled.output(0).shape) != list(RAW_OUTPUT_SHAPE)
                    or self.compiled.output(0).element_type.get_type_name() != "f32"):
                raise ValueError("OpenVINO graph tensor shape/type differs from manifest")
            if (self.compiled.get_property("INFERENCE_NUM_THREADS") != threads
                    or int(self.compiled.get_property("NUM_STREAMS")) != 1
                    or self.compiled.get_property(
                        "INFERENCE_PRECISION_HINT"
                    ).get_type_name() != "f32"):
                raise RuntimeError("OpenVINO CPU thread/stream/precision contract changed")
            self.request = self.compiled.create_infer_request()
        import cv2

        cv2.setNumThreads(1)

    def _infer_raw(self, tensor):
        if self.backend == "onnxruntime":
            return self.session.run(
                [self.output_handle], {self.input_handle: tensor}
            )[0]
        self.request.infer({self.compiled.input(0): tensor}, share_inputs=True)
        return self.request.get_output_tensor(0).data.copy()

    def infer(self, image, *, frame_id, timestamp_s, roi_xyxy=None):
        if (not isinstance(frame_id, (int, np.integer)) or frame_id < 0
                or not isinstance(timestamp_s, (int, float, np.integer, np.floating))
                or not np.isfinite(timestamp_s)):
            raise ValueError("frame_id and capture timestamp must be explicit and finite")
        started = perf_counter()
        transform = YoloLetterboxTransform.create(image.shape[:2], roi_xyxy)
        tensor = transform.prepare(image)
        preprocessed = perf_counter()
        raw = self._infer_raw(tensor)
        inferred = perf_counter()
        detections, audit = postprocess_yolo_raw(raw, transform)
        completed = perf_counter()
        source = self.manifest["model"]["source_id"]
        candidates, cubes = [], []
        for detection in detections:
            item = dict(detection)
            item.update({
                "frame_id": int(frame_id),
                "timestamp_s": float(timestamp_s),
                "source": source,
                "confidence_semantics": "detector_class_score_not_position_variance",
            })
            if detection["kind"] == "cube":
                item["diagnostic_id"] = (
                    f"{source}:{int(frame_id)}:{detection['rank']}:cube"
                )
                item["used_to_filter_points"] = False
                cubes.append(item)
            else:
                item["candidate_id"] = (
                    f"{source}:{int(frame_id)}:{detection['rank']}:{detection['kind']}"
                )
                candidates.append(item)
        overflow = {
            "max_nms": bool(audit["max_nms_dropped_count"]),
            "max_det": bool(audit["max_det_truncation_occurred"]),
        }
        return {
            "frame_id": int(frame_id),
            "timestamp_s": float(timestamp_s),
            "produced_at_unix_s": time(),
            "source": "fresh",
            "detector_source": source,
            "backend": self.backend,
            "device": "CPU",
            "batch_size": 1,
            "threads": self.threads,
            "model_role": self.manifest["model"]["role"],
            "quality_status": self.manifest["model"]["quality_status"],
            "observation_status": (
                "CANDIDATE_OVERFLOW" if any(overflow.values())
                else "UNCALIBRATED_POINT_CANDIDATES"
            ),
            "candidates": candidates,
            "cube_diagnostics": cubes,
            "cube_diagnostics_used_to_filter_points": False,
            "overflow": overflow,
            "truncation_audit": audit,
            "transform": transform.to_dict(),
            "confidence_semantics": "detector_class_score_not_position_variance",
            "timing_ms": {
                "preprocess": (preprocessed - started) * 1000,
                "network": (inferred - preprocessed) * 1000,
                "postprocess": (completed - inferred) * 1000,
                "fresh_total": (completed - started) * 1000,
            },
        }


def yolo_result_to_pose_candidates(result, *, sigma_reference_px):
    """Convert this detector's fresh point view to uncalibrated pose evidence."""
    from core.pose.observations import isotropic_candidate

    if (not isinstance(result, dict) or result.get("source") != "fresh"
            or result.get("device") != "CPU"
            or result.get("confidence_semantics")
            != "detector_class_score_not_position_variance"
            or not isinstance(result.get("detector_source"), str)
            or result.get("backend") not in ("onnxruntime", "openvino")):
        raise ValueError("result is not fresh evidence from YoloPointDetectorCPU")
    if any(result.get("overflow", {}).values()):
        raise ValueError("truncated detector evidence requires explicit recovery handling")
    frame_id = result.get("frame_id")
    timestamp_s = result.get("timestamp_s")
    points = result.get("candidates")
    if not isinstance(points, list):
        raise ValueError("detector candidates must be a list")
    points = sorted(points, key=lambda point: point.get("rank", -1))
    ranks = [point.get("rank") for point in points]
    if len(ranks) != len(set(ranks)):
        raise ValueError("detector candidate ranks must be unique")
    source = (
        f"fresh_yolo_detector_cpu:{result['detector_source']}:{result['backend']}"
    )
    output = []
    for candidate_id, point in enumerate(points):
        if (point.get("frame_id") != frame_id
                or point.get("timestamp_s") != timestamp_s
                or point.get("kind") not in ("vertex", "center")
                or point.get("confidence_semantics")
                != "detector_class_score_not_position_variance"):
            raise ValueError("mixed or malformed YOLO point evidence")
        output.append(isotropic_candidate(
            candidate_id=candidate_id,
            xy_full_px=point["xy_full"],
            kind="corner" if point["kind"] == "vertex" else "center",
            sigma_reference_px=sigma_reference_px,
            detector_confidence=point["confidence_raw"],
            source=source,
            timestamp_s=timestamp_s,
        ))
    return output
