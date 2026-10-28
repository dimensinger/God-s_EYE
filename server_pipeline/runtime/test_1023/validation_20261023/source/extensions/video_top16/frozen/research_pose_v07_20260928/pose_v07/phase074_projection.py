"""Differentiable 14-point geometry for optional projection supervision.

Visible-point masks are supplied from a frozen teacher state; this module
does not infer visibility or use observed point identities.
"""
from __future__ import annotations

import math

import numpy as np
import torch

from pose_v07.common import REPO
from core.utils.cube_model import CENTERS_3D, CORNERS_3D_BASE


BASE_CORNERS = torch.as_tensor(CORNERS_3D_BASE.copy(), dtype=torch.float64)
BASE_CENTERS = torch.as_tensor(CENTERS_3D.copy(), dtype=torch.float64)
ROTATION_LIMIT = math.radians(40.)
LAYER_LIMIT = math.radians(40.)
TRANSLATION_LIMIT = 4.5  # original model side length 3 times 1.5


def _skew(v: torch.Tensor) -> torch.Tensor:
    zero = torch.zeros_like(v[..., 0])
    x, y, z = v.unbind(-1)
    return torch.stack((zero, -z, y, z, zero, -x, -y, x, zero), dim=-1).reshape(*v.shape[:-1], 3, 3)


def rotation_matrix(rotvec: torch.Tensor) -> torch.Tensor:
    """Stable Rodrigues map with a Taylor limit at zero."""
    if rotvec.shape[-1] != 3:
        raise ValueError("Expected rotation vectors")
    angle2 = (rotvec * rotvec).sum(-1, keepdim=True)
    angle = angle2.sqrt()
    small = angle2 < 1e-8
    angle_safe = angle.clamp_min(1e-12)
    angle2_safe = angle2.clamp_min(1e-24)
    a = torch.where(small, 1 - angle2 / 6 + angle2 * angle2 / 120,
                    torch.sin(angle) / angle_safe)
    b = torch.where(small, .5 - angle2 / 24 + angle2 * angle2 / 720,
                    (1 - torch.cos(angle)) / angle2_safe)
    k = _skew(rotvec)
    eye = torch.eye(3, dtype=rotvec.dtype, device=rotvec.device).expand_as(k)
    return eye + a[..., None] * k + b[..., None] * (k @ k)


def projected_points(start: torch.Tensor, raw: torch.Tensor,
                     intrinsics: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply the original bounded update and project its eight corners/six centers."""
    if start.ndim != 2 or start.shape[-1] != 8 or raw.shape != start.shape or intrinsics.shape != (len(start), 3, 3):
        raise ValueError("Expected Bx8 states and Bx3x3 camera matrices")
    if start.dtype != raw.dtype or start.dtype != intrinsics.dtype:
        raise ValueError("Mixed precision is not allowed")
    raw = raw.clamp(-1., 1.)
    rotation = rotation_matrix(raw[:, :3] * ROTATION_LIMIT) @ rotation_matrix(start[:, :3])
    translation = start[:, 3:6] + raw[:, 3:6] * TRANSLATION_LIMIT
    angles = start[:, 6:8] + raw[:, 6:8] * LAYER_LIMIT
    base = BASE_CORNERS.to(dtype=start.dtype, device=start.device).expand(len(start), -1, -1).clone()
    theta = torch.cat((-angles[:, 0:1].expand(-1, 4), angles[:, 1:2].expand(-1, 4)), dim=1)
    cosine, sine = theta.cos(), theta.sin()
    x, y = base[:, :, 0].clone(), base[:, :, 1].clone()
    base[:, :, 0] = x * cosine - y * sine
    base[:, :, 1] = x * sine + y * cosine
    centers = BASE_CENTERS.to(dtype=start.dtype, device=start.device).expand(len(start), -1, -1)
    points = torch.cat((base, centers), dim=1)
    camera = points @ rotation.transpose(-1, -2) + translation[:, None, :]
    depth = camera[:, :, 2]
    homogeneous = camera @ intrinsics.transpose(-1, -2)
    uv = homogeneous[:, :, :2] / homogeneous[:, :, 2:3]
    return uv, depth


def projection_loss(start: torch.Tensor, predicted_raw: torch.Tensor,
                    teacher_raw: torch.Tensor, intrinsics: torch.Tensor,
                    teacher_visible: torch.Tensor, roi_long_side: torch.Tensor,
                    improved: torch.Tensor) -> torch.Tensor:
    if teacher_visible.shape != (len(start), 14) or roi_long_side.shape != (len(start),):
        raise ValueError("Invalid frozen teacher visibility or ROI scale")
    predicted_uv, predicted_depth = projected_points(start, predicted_raw, intrinsics)
    teacher_uv, teacher_depth = projected_points(start, teacher_raw, intrinsics)
    visible = teacher_visible.bool()
    if torch.any(predicted_depth[visible] <= 0) or torch.any(teacher_depth[visible] <= 0):
        raise FloatingPointError("A supervised point has nonpositive depth")
    if not torch.isfinite(predicted_uv[visible]).all() or not torch.isfinite(teacher_uv[visible]).all():
        raise FloatingPointError("Nonfinite projected supervised point")
    per_axis = torch.nn.functional.smooth_l1_loss(
        predicted_uv / roi_long_side[:, None, None],
        teacher_uv / roi_long_side[:, None, None],
        beta=.01, reduction="none")
    per_point = per_axis.mean(-1)
    count = visible.sum(-1)
    per_sample = (per_point * visible).sum(-1) / count.clamp_min(1)
    sample_weight = torch.where(improved.bool(), 4., 1.)
    return (per_sample * sample_weight).mean()
