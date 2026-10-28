"""Soft detector-box evidence in the same full-image coordinate system as K."""
from __future__ import annotations

from dataclasses import dataclass
import cv2
import numpy as np

from core.metrics.facelet_geometry import build_facelet_geometry
from .robust_d4_matching import huber_norm


@dataclass(frozen=True)
class BBoxEvidence:
    xyxy: tuple[float, float, float, float]
    normalized_residual: tuple[float, float, float, float]
    cost: float


def canonical_xyxy(box, *, box_format="xywh"):
    """Convert an explicitly declared box format; reject ambiguous guessing."""
    values = np.asarray(box, dtype=np.float64).reshape(4)
    if not np.all(np.isfinite(values)):
        raise ValueError("bbox must be finite")
    x0, y0, a, b = values
    if box_format == "xyxy":
        x1, y1 = a, b
    elif box_format == "xywh":
        if a <= 0 or b <= 0:
            raise ValueError("bbox width and height must be positive")
        x1, y1 = x0+a, y0+b
    else:
        raise ValueError("box_format must be 'xywh' or 'xyxy'")
    if x1 <= x0 or y1 <= y0:
        raise ValueError("bbox must have positive extent")
    return (float(x0), float(y0), float(x1), float(y1))


def projected_cube_xyxy(q, K):
    q = np.asarray(q, dtype=np.float64).reshape(8)
    corners = build_facelet_geometry(active_axis='z',
        positive_layer_angle_deg=float(np.degrees(q[6])),
        negative_layer_angle_deg=float(np.degrees(q[7]))).corners_model.reshape(-1,3)
    if np.any((corners @ cv2.Rodrigues(q[:3])[0].T + q[3:6])[:,2]<=0):
        raise ValueError('candidate envelope crosses camera plane')
    projected, _ = cv2.projectPoints(corners, q[:3], q[3:6], K, None)
    points = projected.reshape(-1, 2)
    return (float(points[:, 0].min()), float(points[:, 1].min()),
            float(points[:, 0].max()), float(points[:, 1].max()))


def bbox_evidence(q, K, observed_box, *, box_format="xywh", center_fraction=0.02,
                  min_center_px=3.0, log_scale_sigma=0.05, huber_delta=2.0,
                  maximum_cost=25.):
    """Return a bounded soft cost; it never accepts/rejects a pose by itself."""
    ox0, oy0, ox1, oy1 = canonical_xyxy(observed_box, box_format=box_format)
    px0, py0, px1, py1 = projected_cube_xyxy(q, K)
    observed_center = np.array([(ox0+ox1)/2, (oy0+oy1)/2])
    predicted_center = np.array([(px0+px1)/2, (py0+py1)/2])
    observed_size = np.array([ox1-ox0, oy1-oy0])
    predicted_size = np.array([px1-px0, py1-py0])
    centre_sigma = np.maximum(float(min_center_px), observed_size*float(center_fraction))
    residual = np.concatenate(((predicted_center-observed_center)/centre_sigma,
                               np.log(predicted_size/observed_size)/float(log_scale_sigma)))
    return BBoxEvidence((px0, py0, px1, py1), tuple(float(x) for x in residual),
                        float(min(maximum_cost,huber_norm(
                            np.maximum(np.abs(residual)-1.,0.), huber_delta).sum())))
