"""Step B0 profiling counters shared by the top64 solver and its helpers.

These are pure counters and timers: they never feed back into a computation, so
instrumenting a hot path cannot change any candidate. ``solve_observation``
resets the record before each frame and copies it into the returned row.
"""
from __future__ import annotations

PROFILE = {
    "distance_calls": 0,
    "distinct_calls": 0,
    "distinct_pairs": 0,
    "distinct_ms": 0.0,
    "select64_calls": 0,
    "select64_ms": 0.0,
    "prior_calls": 0,
    "prior_ms": 0.0,
    "prior_items": 0,
    "prior_project_failures": 0,
}


def reset() -> None:
    for key, value in PROFILE.items():
        PROFILE[key] = 0 if isinstance(value, int) else 0.0
