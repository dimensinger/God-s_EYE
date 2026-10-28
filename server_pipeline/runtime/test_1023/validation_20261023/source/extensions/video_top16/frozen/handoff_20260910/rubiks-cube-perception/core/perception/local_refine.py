"""Bounded original-image normal scans for proposed cube surface edges.

Inputs are projected hypotheses and the current visible-mask probabilities,
never GT visibility/identity. Only local image evidence produces observations.
Dark seams use the centre between opposite transitions; a sticker's single
boundary is not silently substituted for the centre of a cube grid seam.
"""
from __future__ import annotations
from dataclasses import dataclass
import math
from time import perf_counter
import cv2
import numpy as np


@dataclass(frozen=True)
class LineSearchHint:
    edge_id: int
    endpoints_full_px: np.ndarray
    endpoints_base_xyz_model: np.ndarray
    layer_role: str
    edge_kind: str = "dark_seam"
    polarity: int = 0

    def __post_init__(self):
        for name, shape in (("endpoints_full_px", (2, 2)), ("endpoints_base_xyz_model", (2, 3))):
            value = np.asarray(getattr(self, name), dtype=np.float64).copy()
            if value.shape != shape or not np.isfinite(value).all():
                raise ValueError(f"{name} must be finite {shape}")
            value.setflags(write=False)
            object.__setattr__(self, name, value)
        if self.layer_role not in ("STATIC", "POSITIVE", "NEGATIVE"):
            raise ValueError("explicit dynamic layer role required")
        if self.edge_kind not in ("dark_seam", "signed_transition"):
            raise ValueError("unsupported image edge contract")
        if self.edge_kind == "signed_transition" and self.polarity not in (-1, 1):
            raise ValueError("a signed transition requires an explicit polarity")
        if isinstance(self.edge_id, bool) or not isinstance(self.edge_id, int) or self.edge_id < 0:
            raise ValueError("edge_id must be a nonnegative integer")


def _subpixel_maximum(values, index):
    if index == 0 or index == len(values)-1:
        return float(index)
    a, b, c = values[index-1:index+2]
    denominator = a-2*b+c
    correction = .5*(a-c)/denominator if denominator < -1e-8 else 0.0
    return float(index+np.clip(correction, -.5, .5))


def search_surface_edges(image, hints, *, visible_probability, timestamp_s,
                         search_half_width=3, samples_per_edge=3,
                         minimum_gradient=10.0, minimum_mask_probability=.6,
                         variance_reference_px2=1.0):
    start = perf_counter()
    hints = tuple(hints)
    if len(hints) > 16 or samples_per_edge != 3 or search_half_width not in (3, 8):
        raise ValueError("first edge tier is <=16 edges x3 samples, radius3/8 original pixels")
    if len({hint.edge_id for hint in hints}) != len(hints):
        raise ValueError("edge IDs must be unique")
    if image.ndim != 3 or image.shape[2] != 3 or image.dtype != np.uint8:
        raise ValueError("original BGR uint8 frame required")
    if not np.isfinite(timestamp_s) or not math.isfinite(variance_reference_px2) or variance_reference_px2 <= 0:
        raise ValueError("finite timestamp and positive reference variance required")
    if not math.isfinite(minimum_gradient) or minimum_gradient <= 0 or not 0 < minimum_mask_probability < 1:
        raise ValueError("invalid image evidence thresholds")
    diagnostics, entries = [], []
    if visible_probability is None:
        return {"accepted": [], "diagnostics": [{"reason": "NO_CURRENT_VISIBLE_MASK"}], "elapsed_ms": (perf_counter()-start)*1000}
    mask = np.asarray(visible_probability, dtype=np.float32)
    if mask.shape != image.shape[:2]:
        raise ValueError("visible probability must be in original-image coordinates")
    for hint in hints:
        delta = hint.endpoints_full_px[1]-hint.endpoints_full_px[0]
        length = float(np.linalg.norm(delta))
        if length < 12:
            diagnostics.append({"edge_id": hint.edge_id, "reason": "SEGMENT_TOO_SHORT"})
            continue
        normal = np.array([-delta[1], delta[0]])/length
        for sample_index, fraction in enumerate((.25, .5, .75)):
            centre = (1-fraction)*hint.endpoints_full_px[0]+fraction*hint.endpoints_full_px[1]
            body = (1-fraction)*hint.endpoints_base_xyz_model[0]+fraction*hint.endpoints_base_xyz_model[1]
            entries.append((hint, sample_index, centre, normal, body))
    if not entries:
        return {"accepted": [], "diagnostics": diagnostics, "elapsed_ms": (perf_counter()-start)*1000}
    shifts = np.arange(-search_half_width-1, search_half_width+2, dtype=np.float64)
    centres = np.array([entry[2] for entry in entries])
    normals = np.array([entry[3] for entry in entries])
    positions = centres[:, None]+normals[:, None]*shifts[None, :, None]
    xs, ys = positions[..., 0].astype(np.float32), positions[..., 1].astype(np.float32)
    pixels = cv2.remap(image, xs, ys, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    probabilities = cv2.remap(mask, xs, ys, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=float("nan"))
    intensities = pixels.astype(np.float32) @ np.array([.114, .587, .299], np.float32)
    gradients = .5*(intensities[:, 2:]-intensities[:, :-2])
    accepted = []
    for row, (hint, sample_index, centre, normal, body) in enumerate(entries):
        record = {"edge_id": hint.edge_id, "sample_index": sample_index}
        if np.any((probabilities[row] < 0) | (probabilities[row] > 1)):
            diagnostics.append({**record, "reason": "INVALID_MASK_PROBABILITY"})
            continue
        if not np.isfinite(probabilities[row]).all() or np.min(probabilities[row]) < minimum_mask_probability:
            diagnostics.append({**record, "reason": "MASK_UNKNOWN_OR_OCCLUSION_BOUNDARY"})
            continue
        gradient = gradients[row]
        if hint.edge_kind == "signed_transition":
            strength = gradient*hint.polarity
            index = int(np.argmax(strength))
            peak = float(strength[index])
            rivals = strength.copy()
            rivals[max(0, index-1):index+2] = 0
            if peak < minimum_gradient or peak < 1.5*float(rivals.max(initial=0)):
                diagnostics.append({**record, "reason": "WEAK_OR_AMBIGUOUS_TRANSITION"})
                continue
            if index in (0, len(gradient)-1):
                diagnostics.append({**record, "reason": "PEAK_AT_SEARCH_LIMIT"})
                continue
            shift = _subpixel_maximum(strength, index)-search_half_width
            contrast = peak
        else:
            negative = [i for i in range(1, len(gradient)-1) if -gradient[i] >= minimum_gradient and -gradient[i] >= -gradient[i-1] and -gradient[i] >= -gradient[i+1]]
            positive = [i for i in range(1, len(gradient)-1) if gradient[i] >= minimum_gradient and gradient[i] >= gradient[i-1] and gradient[i] >= gradient[i+1]]
            pairs = []
            for left in negative:
                for right in positive:
                    if not 1 <= right-left <= 6:
                        continue
                    location = (_subpixel_maximum(-gradient, left)+_subpixel_maximum(gradient, right))/2-search_half_width
                    strength = min(float(-gradient[left]), float(gradient[right]))
                    pairs.append((strength, location, left, right))
            pairs.sort(reverse=True)
            # Multiple plausible seams in this narrow strip are not resolved by
            # preferring whichever is closest to the predicted pose.
            if not pairs or (len(pairs) > 1 and pairs[1][0] > .8*pairs[0][0] and abs(pairs[1][1]-pairs[0][1]) > .75):
                diagnostics.append({**record, "reason": "NO_UNIQUE_DARK_SEAM"})
                continue
            contrast, shift, _, _ = pairs[0]
        if abs(shift) > search_half_width:
            diagnostics.append({**record, "reason": "CORRECTION_EXCEEDS_SEARCH"})
            continue
        observed = centre+normal*shift
        accepted.append({**record, "observation_id": hint.edge_id*3+sample_index,
                         "body_base_xyz_model": body.tolist(), "layer_role": hint.layer_role,
                         "observed_full_px": observed.tolist(), "normal_full_px": normal.tolist(),
                         "variance_normal_px2": float(variance_reference_px2), "variance_calibrated": False,
                         "detector_confidence": min(1.0, contrast/40), "source": hint.edge_kind,
                         "timestamp_s": float(timestamp_s), "normal_displacement_px": float(shift),
                         "image_gradient_strength": float(contrast)})
    return {"accepted": accepted, "diagnostics": diagnostics, "sampled_strips": len(entries),
            "sampled_image_positions": int(xs.size), "variance_status": "UNCALIBRATED_REFERENCE",
            "elapsed_ms": (perf_counter()-start)*1000}


def to_pose_edge_observations(search_result):
    from core.pose.edge_observations import BodyPoint, EdgeObservation, LayerRole
    return tuple(EdgeObservation(observation_id=entry["observation_id"], edge_id=entry["edge_id"],
        sample_index=entry["sample_index"], body_point=BodyPoint(np.array(entry["body_base_xyz_model"]), LayerRole(entry["layer_role"])),
        observed_full_px=np.array(entry["observed_full_px"]), normal_full_px=np.array(entry["normal_full_px"]),
        variance_normal_px2=entry["variance_normal_px2"], detector_confidence=entry["detector_confidence"],
        source=entry["source"], timestamp_s=entry["timestamp_s"], variance_calibrated=False)
        for entry in search_result["accepted"])
