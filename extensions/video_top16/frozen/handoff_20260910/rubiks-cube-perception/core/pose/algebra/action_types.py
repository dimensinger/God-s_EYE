"""Result contracts extracted from the offline action-matrix prototype.

The production fixed-template solvers need these immutable result containers,
but none of the prototype's Macaulay construction, QR, RREF, or dynamic row
selection belongs on the online import path.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class ActionMatrixDiagnostics:
    macaulay_degree: int
    row_count: int
    column_count: int
    rank: int
    quotient_dimension: int
    basis_max_degree: int
    pivot_min_abs: float
    pivot_ratio: float
    basis_signature: str


@dataclass(frozen=True)
class ActionMatrixResult:
    roots: np.ndarray
    residuals: np.ndarray
    diagnostics: ActionMatrixDiagnostics


__all__ = ["ActionMatrixDiagnostics", "ActionMatrixResult"]
