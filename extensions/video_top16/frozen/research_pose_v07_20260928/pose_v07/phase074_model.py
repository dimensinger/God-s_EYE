"""Candidate-conditioned model contracts for the optional v0.7.4 study.

This file defines model inputs only. It never reads labels or frame identities.
"""
from __future__ import annotations

import numpy as np
import torch
from scipy.spatial.transform import Rotation
from torch import nn

from pose_v07.common import V6  # also registers the read-only v0.6 source tree
from pose_v06.model_067 import (
    MAX_OBSERVATIONS, OBS_FEATURES, TEMPLATE_FEATURES, TEMPLATE_POINTS,
    _pooled, encode_candidate,
)


BASE_CONTEXT = 13
BRANCH_CONTEXT = 22


def branch_context(q: np.ndarray) -> np.ndarray:
    """Nine observation-independent coordinates of the current candidate."""
    q = np.asarray(q, dtype=np.float64)
    if q.shape != (8,) or not np.isfinite(q).all():
        raise ValueError("Invalid candidate")
    rotation = Rotation.from_rotvec(q[:3]).as_matrix()
    direction = q[3:6] / max(float(np.linalg.norm(q[3:6])), 1e-12)
    return np.r_[rotation[:, :2].reshape(-1, order="F"), direction].astype(np.float32)


def encode_candidate_I(data: dict, q: np.ndarray, projected_xy: np.ndarray,
                       visible_mask: np.ndarray):
    observed, observed_mask, projected, projected_mask, context = encode_candidate(
        data, q, projected_xy, visible_mask)
    context_I = np.r_[context, branch_context(q)]
    if context_I.shape != (BRANCH_CONTEXT,) or not np.isfinite(context_I).all():
        raise ValueError("Invalid branch context")
    return observed, observed_mask, projected, projected_mask, context_I


class CandidateCorrectionI(nn.Module):
    """The original model with only nine additional context coordinates."""

    def __init__(self):
        super().__init__()
        self.observed = nn.Sequential(nn.Linear(OBS_FEATURES, 64), nn.SiLU(),
                                      nn.Linear(64, 64), nn.SiLU())
        self.projected = nn.Sequential(nn.Linear(TEMPLATE_FEATURES, 64), nn.SiLU(),
                                       nn.Linear(64, 64), nn.SiLU())
        self.head = nn.Sequential(nn.Linear(256 + BRANCH_CONTEXT, 128), nn.SiLU(),
                                  nn.Linear(128, 128), nn.SiLU(), nn.Linear(128, 8),
                                  nn.Tanh())
        if sum(p.numel() for p in self.parameters()) > 250_000:
            raise ValueError("Model is larger than the v0.7.4 limit")

    def forward(self, observed: torch.Tensor, observed_mask: torch.Tensor,
                projected: torch.Tensor, projected_mask: torch.Tensor,
                context: torch.Tensor):
        if (observed.ndim != 3 or observed.shape[-1] != OBS_FEATURES or
                observed_mask.shape != observed.shape[:2] or
                projected.ndim != 3 or projected.shape[-2:] !=
                (TEMPLATE_POINTS, TEMPLATE_FEATURES) or
                projected_mask.shape != projected.shape[:2] or
                context.shape != (observed.shape[0], BRANCH_CONTEXT)):
            raise ValueError("Invalid candidate point-set input shape")
        a = _pooled(self.observed(observed), observed_mask)
        b = _pooled(self.projected(projected), projected_mask)
        return self.head(torch.cat((a, b, context), dim=-1))


def feature_contract() -> dict:
    return {
        "observed": [MAX_OBSERVATIONS, OBS_FEATURES],
        "projected": [TEMPLATE_POINTS, TEMPLATE_FEATURES],
        "context_baseline": BASE_CONTEXT,
        "context_I": BRANCH_CONTEXT,
        "context_I_added": ["R_column_0_xyz", "R_column_1_xyz", "unit_t_xyz"],
        "model_I_parameters": sum(p.numel() for p in CandidateCorrectionI().parameters()),
        "target": "unchanged eight-parameter bounded teacher correction",
    }
