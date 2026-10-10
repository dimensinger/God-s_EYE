"""Bounded multi-peak decoding; confidence and covariance remain uncalibrated."""
from __future__ import annotations
import numpy as np


def decode_heatmaps(heatmap, offset, transform, threshold=0.2, limits=(24, 16), frame_id=None):
    import cv2
    heatmap = np.asarray(heatmap)
    offset = np.asarray(offset)
    if heatmap.ndim != 3 or heatmap.shape[0] != 2 or offset.shape != (4, *heatmap.shape[1:]):
        raise ValueError("expected H[2,h,w], O[4,h,w]")
    if not np.isfinite(heatmap).all() or not np.isfinite(offset).all():
        raise ValueError("nonfinite output")
    if np.any(offset < 0) or np.any(offset > 1):
        raise ValueError("offset must be a bounded fractional cell in [0,1]")
    if not (0 < threshold < 1) or len(limits) != 2 or min(limits) < 1:
        raise ValueError("invalid threshold or candidate limits")
    probability = 1/(1+np.exp(-np.clip(heatmap.astype(np.float64), -60, 60)))
    candidates, overflow, suppressed = [], {}, {}
    for label, kind in enumerate(("vertex", "center")):
        p = probability[label].astype(np.float32)
        peaks = (p >= threshold) & (p == cv2.dilate(p, np.ones((3, 3), np.uint8)))
        # Collapse connected equal-valued plateaus; do not output an entire flat head.
        count, components = cv2.connectedComponents(peaks.astype(np.uint8), connectivity=8)
        points = []
        for component in range(1, count):
            ys, xs = np.where(components == component)
            order = np.lexsort((xs, ys, -p[ys, xs]))
            i = order[0]
            points.append((float(p[ys[i], xs[i]]), int(ys[i]), int(xs[i])))
        suppressed[kind] = int(peaks.sum())-len(points)
        # Spatial buckets first protect coverage, then fill by global score.
        points.sort(key=lambda q: (-q[0], q[1], q[2]))
        best, remainder, occupied = [], [], set()
        hh, ww = p.shape
        for point in points:
            bucket = (min(3, point[1]*4//hh), min(3, point[2]*4//ww))
            if bucket not in occupied:
                best.append(point)
                occupied.add(bucket)
            else:
                remainder.append(point)
        selected = (best + remainder)[:limits[label]]
        overflow[kind] = max(0, len(points)-len(selected))
        for confidence, y, x in selected:
            xy = 2*(np.array([x, y], dtype=np.float64)+offset[2*label:2*label+2, y, x])
            full = transform.map_points(xy, inverse=True)
            candidates.append({"candidate_id": f"{frame_id}:{kind}:{y}:{x}", "kind": kind,
                               "xy_full": full.tolist(), "confidence_raw": confidence,
                               "covariance_full": None, "calibration_status": "UNCALIBRATED",
                               "source": "heatmap", "duplicate_group": None, "frame_id": frame_id})
    return {"candidates": candidates, "overflow": overflow, "plateau_suppressed": suppressed,
            "calibration_status": "UNCALIBRATED"}
