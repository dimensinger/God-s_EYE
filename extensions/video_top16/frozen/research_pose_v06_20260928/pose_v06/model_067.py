"""Untrained, candidate-conditioned point-set model for optional v0.6.7.

This module defines the input contract and bounded local update. It does not
load a checkpoint, label data, or replace the deterministic pose pipeline.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from scipy.spatial.transform import Rotation
from torch import nn


OBS_FEATURES = 8
TEMPLATE_FEATURES = 5
CONTEXT_FEATURES = 13
MAX_OBSERVATIONS = 64
TEMPLATE_POINTS = 14


@dataclass(frozen=True)
class CorrectionLimits:
    rotation_degrees: float = 40.0
    translation_cube_sides: float = 1.5
    layer_degrees: float = 40.0


def _pooled(values: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    mask = mask.bool()
    active = mask.unsqueeze(-1)
    count = active.sum(dim=1).clamp(min=1)
    mean = (values * active).sum(dim=1) / count
    maximum = values.masked_fill(~active, torch.finfo(values.dtype).min).max(dim=1).values
    maximum = torch.where(mask.any(dim=1, keepdim=True), maximum,
                          torch.zeros_like(maximum))
    return torch.cat((mean, maximum), dim=-1)


class CandidateCorrection(nn.Module):
    """Order-invariant point encoder, under the plan's 250k parameter limit."""

    def __init__(self) -> None:
        super().__init__()
        self.observed = nn.Sequential(nn.Linear(OBS_FEATURES, 64), nn.SiLU(),
                                      nn.Linear(64, 64), nn.SiLU())
        self.projected = nn.Sequential(nn.Linear(TEMPLATE_FEATURES, 64), nn.SiLU(),
                                       nn.Linear(64, 64), nn.SiLU())
        self.head = nn.Sequential(nn.Linear(256 + CONTEXT_FEATURES, 128), nn.SiLU(),
                                  nn.Linear(128, 128), nn.SiLU(), nn.Linear(128, 8),
                                  nn.Tanh())
        if sum(p.numel() for p in self.parameters()) > 250000:
            raise ValueError("Model is larger than v0.6.7 allows")

    def forward(self, observed: torch.Tensor, observed_mask: torch.Tensor,
                projected: torch.Tensor, projected_mask: torch.Tensor,
                context: torch.Tensor) -> torch.Tensor:
        if (observed.ndim != 3 or observed.shape[-1] != OBS_FEATURES or
                observed_mask.shape != observed.shape[:2] or
                projected.ndim != 3 or projected.shape[-2:] !=
                (TEMPLATE_POINTS, TEMPLATE_FEATURES) or
                projected_mask.shape != projected.shape[:2] or
                context.shape != (observed.shape[0], CONTEXT_FEATURES)):
            raise ValueError("Invalid candidate point-set input shape")
        a = _pooled(self.observed(observed), observed_mask)
        b = _pooled(self.projected(projected), projected_mask)
        return self.head(torch.cat((a, b, context), dim=-1))


def encode_candidate(data: dict, q: np.ndarray, projected_xy: np.ndarray,
                     visible_mask: np.ndarray) -> tuple[np.ndarray, np.ndarray,
                                                         np.ndarray, np.ndarray,
                                                         np.ndarray]:
    """Encode R1 observation and one candidate; no GT or frame id is read."""
    q = np.asarray(q, dtype=np.float64)
    uv = np.asarray(projected_xy, dtype=np.float64)
    visible = np.asarray(visible_mask, dtype=bool)
    xy = np.asarray(data["xy"], dtype=np.float64)
    kind = np.asarray(data["kind"], dtype=np.int64)
    confidence = np.asarray(data["weight"], dtype=np.float64)
    roi = np.asarray(data["roi"], dtype=np.float64)
    K = np.asarray(data["K"], dtype=np.float64)
    if (q.shape != (8,) or uv.shape != (TEMPLATE_POINTS, 2) or
            visible.shape != (TEMPLATE_POINTS,) or xy.ndim != 2 or
            xy.shape[1] != 2 or len(xy) > MAX_OBSERVATIONS or
            kind.shape != (len(xy),) or confidence.shape != (len(xy),) or
            roi.shape != (4,) or K.shape != (3, 3) or
            not np.isfinite(q).all() or not np.isfinite(xy).all() or
            not np.isfinite(uv).all()):
        raise ValueError("Invalid candidate geometry or observation")
    extent = roi[2:] - roi[:2]
    if np.any(extent <= 0):
        raise ValueError("Invalid ROI")
    scale = float(max(extent))
    origin = (roi[:2] + roi[2:]) * .5
    normalized_obs = (xy - origin) / scale
    normalized_uv = (uv - origin) / scale
    template_kind = np.r_[np.zeros(8), np.ones(6)]
    nearest = np.ones(len(xy), dtype=np.float64)
    residual_xy = np.zeros((len(xy), 2), dtype=np.float64)
    nearest_valid = np.zeros(len(xy), dtype=np.float64)
    for i, (point, category) in enumerate(zip(normalized_obs, kind)):
        valid = visible & (template_kind == category)
        if np.any(valid):
            differences = point - normalized_uv[valid]
            distances = np.linalg.norm(differences, axis=1)
            nearest_index = int(np.argmin(distances))
            nearest[i] = min(float(distances[nearest_index]), 1.0)
            residual_xy[i] = np.clip(differences[nearest_index], -1., 1.)
            nearest_valid[i] = 1.
    observed = np.zeros((MAX_OBSERVATIONS, OBS_FEATURES), dtype=np.float32)
    observed[:len(xy)] = np.column_stack((normalized_obs, kind,
                                          np.clip(confidence, .05, 1.),
                                          residual_xy, nearest, nearest_valid))
    observed_mask = np.zeros(MAX_OBSERVATIONS, dtype=bool)
    observed_mask[:len(xy)] = True
    projected = np.column_stack((normalized_uv, template_kind,
                                  visible.astype(float), np.ones(TEMPLATE_POINTS))).astype(np.float32)
    # Rotations and layer angles enter as bounded normalized state information.
    distance_sides = float(np.linalg.norm(q[3:6]) / 3.0)
    context = np.array((K[0, 0] / scale, K[1, 1] / scale,
                        extent[0] / scale, extent[1] / scale,
                        len(xy) / MAX_OBSERVATIONS,
                        float(np.mean(kind == 0)) if len(kind) else 0.,
                        float(np.mean(kind == 1)) if len(kind) else 0.,
                        float(np.mean(visible)), distance_sides / 20.0,
                        np.sin(q[6]), np.cos(q[6]),
                        np.sin(q[7]), np.cos(q[7])), dtype=np.float32)
    return observed, observed_mask, projected, visible.copy(), context


def apply_bounded_update(q: np.ndarray, raw: np.ndarray,
                         limits: CorrectionLimits = CorrectionLimits()) -> np.ndarray:
    """Compose a local rotation, scale translation by cube side, wrap angles."""
    q = np.asarray(q, dtype=np.float64)
    raw = np.asarray(raw, dtype=np.float64)
    if q.shape != (8,) or raw.shape != (8,) or not np.isfinite(q).all() or not np.isfinite(raw).all():
        raise ValueError("Nonfinite or malformed correction")
    bounded = np.clip(raw, -1.0, 1.0)
    step = bounded[:3] * np.deg2rad(limits.rotation_degrees)
    rotation = Rotation.from_rotvec(step) * Rotation.from_rotvec(q[:3])
    result = q.copy()
    result[:3] = rotation.as_rotvec()
    result[3:6] += bounded[3:6] * (3.0 * limits.translation_cube_sides)
    result[6:8] = (q[6:8] + bounded[6:8] * np.deg2rad(limits.layer_degrees) +
                   np.pi) % (2 * np.pi) - np.pi
    return result
