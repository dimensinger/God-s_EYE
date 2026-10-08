"""Exact two-level point matching used by the observation-prior dataset.

The primary objective is maximum cardinality inside the distance gate.  Only
among matchings with that cardinality do we minimise total distance.  This is
deliberately different from running an unconstrained Hungarian assignment and
discarding pairs outside the gate afterwards.
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import linear_sum_assignment


def pairwise_distances(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    left = np.asarray(left, dtype=float).reshape(-1, 2)
    right = np.asarray(right, dtype=float).reshape(-1, 2)
    if not len(left) or not len(right):
        return np.empty((len(left), len(right)), dtype=float)
    return np.linalg.norm(left[:, None, :] - right[None, :, :], axis=2)


def gated_assignment(cost: np.ndarray, allowed: np.ndarray) -> list[tuple[int, int]]:
    """Return a max-cardinality, then min-cost, one-to-one assignment."""
    cost = np.asarray(cost, dtype=float)
    allowed = np.asarray(allowed, dtype=bool)
    if cost.ndim != 2 or cost.shape != allowed.shape:
        raise ValueError("cost and allowed must be equal-shaped matrices")
    if not np.all(np.isfinite(cost)):
        raise ValueError("cost must be finite")
    n, m = cost.shape
    if not n or not m:
        return []

    # A pair of unmatched real vertices costs 2*penalty.  Any allowed edge is
    # cheaper, so cardinality is maximised before edge costs can matter.
    scale = max(1.0, float(np.max(np.abs(cost))))
    penalty = (min(n, m) + 1) * (scale + 1.0)
    forbidden = penalty * (n + m + 2)
    matrix = np.full((n + m, n + m), forbidden, dtype=float)
    matrix[:n, :m] = np.where(allowed, cost, forbidden)
    matrix[np.arange(n), m + np.arange(n)] = penalty
    matrix[n + np.arange(m), np.arange(m)] = penalty
    matrix[n:, m:] = 0.0
    rows, cols = linear_sum_assignment(matrix)
    return [
        (int(i), int(j))
        for i, j in zip(rows, cols)
        if i < n and j < m and allowed[i, j]
    ]
