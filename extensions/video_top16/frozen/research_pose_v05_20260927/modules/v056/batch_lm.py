"""Independent damped least-squares steps for a batch of small pose problems.

This is deliberately geometry agnostic.  The caller owns correspondences,
visibility, distance/surface checks, and trial acceptance.  Arrays use the
shape [candidate, residual, parameter] so the normal equations are formed
and solved together on CPU.  No matrix inverse is formed.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class StepResult:
    step: np.ndarray
    solved: np.ndarray
    condition: np.ndarray


def damped_steps(
    residual: np.ndarray,
    jacobian: np.ndarray,
    damping: np.ndarray,
    active: np.ndarray | None = None,
    *,
    diagonal_floor: float = 1e-8,
    bound: float = 1.0,
    diagnose_condition: bool = False,
) -> StepResult:
    """Solve independent ``(J.T J + lambda D) step = -J.T r`` systems.

    A failed or inactive candidate receives a zero step, with ``solved=False``.
    The diagonal scaling is max(diag(J.T J), diagonal_floor).  An individual
    non-finite/singular candidate cannot prevent other candidates progressing.
    The normalized step uses the original optimizer's [-1, 1] parameter box.
    """
    r = np.asarray(residual, dtype=np.float64)
    j = np.asarray(jacobian, dtype=np.float64)
    lam = np.asarray(damping, dtype=np.float64)
    if r.ndim != 2 or j.ndim != 3 or j.shape[:2] != r.shape:
        raise ValueError("Expected residual [B,M] and Jacobian [B,M,P]")
    b, _, p = j.shape
    if lam.shape != (b,) or p not in (6, 8) or diagonal_floor <= 0 or bound <= 0:
        raise ValueError("Invalid damping, parameter count, or scale")
    if active is None:
        active = np.ones(b, dtype=bool)
    else:
        active = np.asarray(active, dtype=bool)
        if active.shape != (b,):
            raise ValueError("Expected active [B]")

    step = np.zeros((b, p), dtype=np.float64)
    solved = np.zeros(b, dtype=bool)
    condition = np.full(b, np.inf, dtype=np.float64)
    valid = active & np.isfinite(lam) & (lam > 0)
    valid &= np.isfinite(r).all(axis=1) & np.isfinite(j).all(axis=(1, 2))
    ids = np.flatnonzero(valid)
    if len(ids) == 0:
        return StepResult(step, solved, condition)

    jj = j[ids]
    h = np.einsum("bmi,bmj->bij", jj, jj, optimize=True)
    gradient = np.einsum("bmi,bm->bi", jj, r[ids], optimize=True)
    diagonal = np.maximum(np.diagonal(h, axis1=1, axis2=2), diagonal_floor)
    h[:, np.arange(p), np.arange(p)] += lam[ids, None] * diagonal

    # The stacked solve avoids Python dispatch per candidate on the usual path.
    # A fallback isolates one pathological system without discarding its peers.
    try:
        raw = np.linalg.solve(h, -gradient)
        ok = np.isfinite(raw).all(axis=1)
    except np.linalg.LinAlgError:
        raw = np.zeros((len(ids), p), dtype=np.float64)
        ok = np.zeros(len(ids), dtype=bool)
        for local_id in range(len(ids)):
            try:
                raw[local_id] = np.linalg.solve(h[local_id], -gradient[local_id])
                ok[local_id] = np.isfinite(raw[local_id]).all()
            except np.linalg.LinAlgError:
                pass

    good_ids = ids[ok]
    step[good_ids] = np.clip(raw[ok], -bound, bound)
    solved[good_ids] = True
    if diagnose_condition:
        for local_id, global_id in enumerate(ids):
            if ok[local_id]:
                condition[global_id] = float(np.linalg.cond(h[local_id]))
    return StepResult(step, solved, condition)


def adjusted_damping(
    damping: np.ndarray,
    accepted: np.ndarray,
    attempted: np.ndarray,
    *,
    decrease: float = 3.0,
    increase: float = 10.0,
    minimum: float = 1e-9,
    maximum: float = 1e9,
) -> np.ndarray:
    """Update each candidate independently after a checked trial step."""
    lam = np.asarray(damping, dtype=np.float64)
    yes = np.asarray(accepted, dtype=bool)
    tried = np.asarray(attempted, dtype=bool)
    if lam.ndim != 1 or yes.shape != lam.shape or tried.shape != lam.shape:
        raise ValueError("Damping and masks must have shape [B]")
    if np.any(yes & ~tried) or decrease <= 1 or increase <= 1:
        raise ValueError("Invalid acceptance or damping factors")
    updated = lam.copy()
    updated[tried & yes] /= decrease
    updated[tried & ~yes] *= increase
    return np.clip(updated, minimum, maximum)
