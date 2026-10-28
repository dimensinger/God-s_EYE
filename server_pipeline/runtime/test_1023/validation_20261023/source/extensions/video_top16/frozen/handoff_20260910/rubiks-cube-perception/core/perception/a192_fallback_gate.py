"""Deterministic, GT-free A192 acceptance features and rule evaluation.

The gate deliberately consumes only current-frame A192 points and predicted
ROIs.  It has no import path to GT, n384 predictions, filenames, or frame IDs.
Pose-level G1 features can be added later by passing an explicit diagnostic
dictionary, but missing G1 evidence never causes an optimistic acceptance.
"""
from __future__ import annotations

import math
from typing import Mapping, Sequence

import cv2
import numpy as np


def _finite(value: float) -> bool:
    return isinstance(value, (int, float, np.integer, np.floating)) and math.isfinite(float(value))


def summarize_a192_features(points: Sequence[Mapping], boxes: Sequence[Sequence[float]]) -> dict:
    """Return stable G0 features from online A192 output only."""
    safe_points = []
    for point in points:
        kind = point.get("kind")
        xy = point.get("xy_full")
        confidence = point.get("confidence")
        if kind not in ("center", "vertex") or not isinstance(xy, Sequence) or len(xy) != 2:
            continue
        if not all(_finite(v) for v in xy) or not _finite(confidence):
            continue
        safe_points.append((kind, float(xy[0]), float(xy[1]), float(confidence)))
    valid_boxes = []
    for box in boxes:
        if len(box) != 4 or not all(_finite(v) for v in box):
            continue
        x0, y0, x1, y1 = map(float, box)
        if x1 > x0 and y1 > y0:
            valid_boxes.append((x0, y0, x1, y1))
    if valid_boxes:
        ux0 = min(b[0] for b in valid_boxes)
        uy0 = min(b[1] for b in valid_boxes)
        ux1 = max(b[2] for b in valid_boxes)
        uy1 = max(b[3] for b in valid_boxes)
    else:
        ux0 = uy0 = 0.0
        ux1 = uy1 = 1.0
    width = max(ux1 - ux0, 1e-6)
    height = max(uy1 - uy0, 1e-6)
    by_kind = {kind: [p for p in safe_points if p[0] == kind] for kind in ("center", "vertex")}
    coords = np.asarray([[p[1], p[2]] for p in safe_points], dtype=np.float32)
    if len(coords) >= 3:
        hull = cv2.convexHull(coords)
        hull_ratio = float(cv2.contourArea(hull) / (width * height))
    else:
        hull_ratio = 0.0
    margins = [min((x - ux0) / width, (ux1 - x) / width,
                   (y - uy0) / height, (uy1 - y) / height) for _, x, y, _ in safe_points]
    spans_x = (max((p[1] for p in safe_points), default=ux0) - min((p[1] for p in safe_points), default=ux0)) / width
    spans_y = (max((p[2] for p in safe_points), default=uy0) - min((p[2] for p in safe_points), default=uy0)) / height
    features = {
        "center_count": len(by_kind["center"]),
        "vertex_count": len(by_kind["vertex"]),
        "total_count": len(safe_points),
        "roi_count": len(valid_boxes),
        "center_min_confidence": min((p[3] for p in by_kind["center"]), default=0.0),
        "vertex_min_confidence": min((p[3] for p in by_kind["vertex"]), default=0.0),
        "center_median_confidence": float(np.median([p[3] for p in by_kind["center"]])) if by_kind["center"] else 0.0,
        "vertex_median_confidence": float(np.median([p[3] for p in by_kind["vertex"]])) if by_kind["vertex"] else 0.0,
        "hull_ratio": max(0.0, hull_ratio),
        "span_x": max(0.0, float(spans_x)),
        "span_y": max(0.0, float(spans_y)),
        "min_edge_margin": max(0.0, min(margins, default=0.0)),
        "g1_available": False,
    }
    if not all(_finite(v) for v in features.values() if isinstance(v, (int, float))):
        return {"finite": False, "g1_available": False}
    features["finite"] = True
    return features


def rule_accept(features: Mapping, rule: Mapping) -> bool:
    """Apply an explicit AND rule; malformed or incomplete input rejects."""
    if not features.get("finite", False):
        return False
    if rule.get("require_g1", False) and not features.get("g1_available", False):
        return False
    for name, minimum in rule.get("minimums", {}).items():
        value = features.get(name)
        if not _finite(value) or float(value) < float(minimum):
            return False
    return True


def validate_rule(rule: Mapping) -> dict:
    if not isinstance(rule, Mapping) or not isinstance(rule.get("minimums", {}), Mapping):
        raise ValueError("gate rule must contain a minimums mapping")
    normalized = {"name": str(rule.get("name", "unnamed")), "minimums": {}}
    for name, value in rule.get("minimums", {}).items():
        if not _finite(value):
            raise ValueError(f"non-finite gate threshold: {name}")
        normalized["minimums"][str(name)] = float(value)
    normalized["require_g1"] = bool(rule.get("require_g1", False))
    return normalized
