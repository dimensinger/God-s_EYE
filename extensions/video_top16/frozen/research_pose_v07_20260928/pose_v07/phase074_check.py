"""Non-training numerical checks for optional v0.7.4 variants."""
from __future__ import annotations

import json

import numpy as np
import torch

from pose_v07.common import V6
from pose_v07.phase074_data import SOURCE, INPUT, audit_sources
from pose_v07.phase074_model import CandidateCorrectionI, branch_context
from pose_v07.phase074_projection import projected_points
from pose_v06.model_067 import apply_bounded_update
from tools.pose_speedup_v041.geometry import project
from tools.pose_speedup_v041.refine import input_points
from tools.pose_speedup_v05.baseline import canonical_reference_input


def geometry_check(count: int = 128) -> dict:
    """Compare differentiable projection with the original camera path."""
    if count != 128:
        raise ValueError("The preregistered projection check uses 128 pairs")
    rng = np.random.default_rng(2026092871)
    with np.load(SOURCE / "train/chunk_000.npz", allow_pickle=False) as source:
        ids = rng.choice(len(source["target"]), 128, replace=False)
        frame_ids = source["frame_id"][ids]
        parent_ids = source["parent_id"][ids]
    observations = [json.loads(line) for line in (INPUT / "train/chunk_000/observations.jsonl").read_text(
        encoding="utf-8").splitlines() if line.strip()]
    starts, ks = [], []
    for frame, parent in zip(frame_ids, parent_ids):
        frame = int(frame)
        row = json.loads((SOURCE / "train/rows" / f"{frame:05d}.json").read_text(encoding="utf-8"))
        state = next(item for item in row["teacher_states"] if item["parent_index"] == int(parent))
        data, status = input_points(canonical_reference_input(observations[frame]))
        if data is None:
            raise RuntimeError(f"No observation at training frame {frame}")
        starts.append(state["start"])
        ks.append(data["K"])
    q = np.asarray(starts, dtype=np.float64)
    k = np.asarray(ks, dtype=np.float64)
    raw = rng.uniform(-.7, .7, size=(128, 8))
    qt = torch.from_numpy(q)
    kt = torch.from_numpy(k)
    rt = torch.tensor(raw, dtype=torch.float64, requires_grad=True)
    uv, depth = projected_points(qt, rt, kt)
    reference = np.asarray([project(apply_bounded_update(one, delta), camera)[0]
                            for one, delta, camera in zip(q, raw, k)])
    pixel_error = np.linalg.norm(uv.detach().numpy() - reference, axis=-1)
    maximum = float(pixel_error.max())
    if maximum > 1e-4:
        raise AssertionError(f"Differentiable projection differs by {maximum:.6g} px")
    if not torch.isfinite(uv).all() or not torch.isfinite(depth).all() or torch.any(depth <= 0):
        raise AssertionError("Nonfinite or nonpositive depth in numerical sample")
    # The derivative test uses a smooth interior output and fixed weights.
    weights = torch.tensor(rng.normal(size=(128, 14, 2)), dtype=torch.float64)
    scalar = (uv * weights).mean()
    grad = torch.autograd.grad(scalar, rt)[0].detach().numpy()
    h = 1e-6
    numerical = np.zeros(8, dtype=np.float64)
    for j in range(8):
        step = np.zeros_like(raw)
        step[:, j] = h
        plus = projected_points(qt, torch.from_numpy(raw + step), kt)[0]
        minus = projected_points(qt, torch.from_numpy(raw - step), kt)[0]
        numerical[j] = ((plus - minus) * weights).mean().item() / (2*h)
    analytic = grad.sum(axis=0)
    error = np.abs(analytic - numerical)
    relative = error / np.maximum(np.abs(numerical), 1e-12)
    if np.any((relative > 1e-3) & (error > 1e-5)):
        column = int(np.argmax(error))
        raise AssertionError(f"Projection derivative mismatch: {error.max():.6g}, column={column}, analytic={analytic[column]:.6g}, numerical={numerical[column]:.6g}")
    return {"pairs": count, "max_pixel_error": maximum,
            "max_derivative_absolute_error": float(error.max()),
            "max_derivative_relative_error": float(relative.max()),
            "passed": True}


def run_preparation_checks() -> dict:
    audit = audit_sources()
    model = CandidateCorrectionI()
    if sum(p.numel() for p in model.parameters()) > 250_000:
        raise AssertionError("Model exceeds parameter budget")
    if branch_context(np.r_[np.zeros(3), [0., 0., 30.], np.zeros(2)]).shape != (9,):
        raise AssertionError("Invalid branch feature")
    return {"source_audit": audit, "projection": geometry_check()}


if __name__ == "__main__":
    print(json.dumps(run_preparation_checks(), ensure_ascii=False, indent=2))
