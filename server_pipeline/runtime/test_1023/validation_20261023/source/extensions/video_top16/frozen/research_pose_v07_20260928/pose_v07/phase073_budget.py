"""Pre-registered adjustment budgets and phase 073 selection rules.

This module contains no image data or GT-dependent online routing.  The
validation counts are used only after an entire offline experiment finishes.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass
from typing import Iterable


@dataclass(frozen=True)
class Budget:
    name: str
    model: bool
    outer: int
    max_nfev: int


BASIC_BUDGETS = tuple(
    Budget(f"{prefix}{steps}", model, 1, steps)
    for prefix, model in (("R", False), ("M", True))
    for steps in (2, 4, 6, 8)
)

REMATCH_BUDGETS = (
    Budget("R_2x4", False, 2, 4),
    Budget("M_2x4", True, 2, 4),
)


def pose_config(base: dict, budget: Budget) -> dict:
    """Change exactly the pre-registered strict adjustment budget."""
    result = copy.deepcopy(base)
    result["coarse"]["enabled"] = False
    result["refinement"]["outer"] = budget.outer
    result["refinement"]["max_nfev"] = budget.max_nfev
    return result


def passes_threshold(successes: int, frame_count: int) -> bool:
    """Top-16 must be strictly above 75%, never equal to it."""
    if frame_count <= 0 or successes < 0 or successes > frame_count:
        raise ValueError("Invalid success/frame count")
    return 4 * successes > 3 * frame_count


def rank_validation200(rows: Iterable[dict], baseline_p95_ms: float) -> list[dict]:
    """Rank completed VAL200 budgets; there is no later quality data set.

    Each row includes name, top16, frames, and median three-round p95_ms.
    Quality must strictly exceed 75%, and speed must improve at least 10%
    over the paired full-reference timing without regressing in any round.
    """
    candidates = list(rows)
    for row in candidates:
        if row.get("dataset") != "val200" or int(row["frames"]) != 200:
            raise ValueError("Expected a complete VAL200 result")
        passes_threshold(int(row["top16"]), int(row["frames"]))
    passing = [row for row in candidates if passes_threshold(int(row["top16"]), 200)
               and float(row["p95_ms"]) <= 0.9 * baseline_p95_ms
               and bool(row.get("no_round_regression", False))]
    return sorted(passing, key=lambda row: (
            float(row["p95_ms"]), -int(row["top16"]),
            str(row["name"]).startswith("M"), str(row["name"])))
