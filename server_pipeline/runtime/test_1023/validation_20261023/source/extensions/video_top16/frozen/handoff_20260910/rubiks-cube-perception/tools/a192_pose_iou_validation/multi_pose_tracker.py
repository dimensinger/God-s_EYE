"""Causal Top-K pose-branch tracker for the experimental anonymous solver.

This intentionally keeps several hypotheses instead of accepting one point-fit
winner.  It does not know GT, facelet identity, or a future frame.  The current
solver's state is z-axis continuous layer motion; axis/state transitions are
reported as unsupported rather than silently treated as smooth motion.
"""
from __future__ import annotations

from dataclasses import dataclass
import cv2
import numpy as np


@dataclass(frozen=True)
class PoseBranch:
    q: np.ndarray
    timestamp_s: float
    rotation_velocity: np.ndarray
    translation_velocity: np.ndarray
    layer_velocity: np.ndarray
    cumulative_cost: float
    source: str


@dataclass(frozen=True)
class MultiPoseBelief:
    branches: tuple[PoseBranch, ...]
    last_timestamp_s: float | None
    status: str


def output_to_q(candidate):
    output = candidate["output"]
    if output.get("axis", "z") != "z":
        raise ValueError("experimental tracker currently supports z-axis candidates only")
    return np.concatenate((np.asarray(output["rvec"], dtype=float).reshape(3),
                           np.asarray(output["tvec"], dtype=float).reshape(3),
                           np.radians([float(output.get("theta1_deg", 0.0)),
                                       float(output.get("theta2_deg", 0.0))])))


def _rotation_increment(rotation_velocity, dt):
    return cv2.Rodrigues(np.asarray(rotation_velocity, dtype=float)*float(dt))[0]


def _rotation_velocity(previous_q, current_q, dt):
    if dt <= 0:
        return np.zeros(3)
    previous_R = cv2.Rodrigues(previous_q[:3])[0]
    current_R = cv2.Rodrigues(current_q[:3])[0]
    delta, _ = cv2.Rodrigues(current_R @ previous_R.T)
    return delta.reshape(3)/dt


def predict(branch, timestamp_s):
    dt = float(timestamp_s)-float(branch.timestamp_s)
    if dt < 0:
        raise ValueError("cannot predict a branch backward in time")
    q = np.asarray(branch.q, dtype=float).copy()
    rotation = _rotation_increment(branch.rotation_velocity, dt) @ cv2.Rodrigues(q[:3])[0]
    q[:3] = cv2.Rodrigues(rotation)[0].reshape(3)
    q[3:6] += branch.translation_velocity*dt
    q[6:8] += branch.layer_velocity*dt
    return q


def motion_cost(predicted_q, observed_q, *, rotation_scale_rad=.15,
                translation_scale=0.3, layer_scale_rad=.2):
    predicted_R = cv2.Rodrigues(predicted_q[:3])[0]
    observed_R = cv2.Rodrigues(observed_q[:3])[0]
    rotation_delta, _ = cv2.Rodrigues(observed_R @ predicted_R.T)
    values = np.concatenate((rotation_delta.reshape(3)/rotation_scale_rad,
                             (observed_q[3:6]-predicted_q[3:6])/translation_scale,
                             (observed_q[6:8]-predicted_q[6:8])/layer_scale_rad))
    return float(np.dot(values, values))


def update(belief, candidates, timestamp_s, *, max_branches=64,
           motion_weight=1.0, new_branch_reserve=16):
    """Causally rank current candidates against all prior predicted branches."""
    timestamp_s = float(timestamp_s)
    if belief.last_timestamp_s is not None and timestamp_s <= belief.last_timestamp_s:
        raise ValueError("timestamps must increase strictly")
    candidates = tuple(candidates)
    if not candidates:
        return MultiPoseBelief((), timestamp_s, "PREDICTED_ONLY")
    predicted = [(branch, predict(branch, timestamp_s)) for branch in belief.branches]
    ranked = []
    for index, candidate in enumerate(candidates):
        q = output_to_q(candidate)
        observation_cost = float(candidate["observation_cost"])
        if predicted:
            parent_index, (parent, prior) = min(
                enumerate(predicted), key=lambda value: motion_cost(value[1][1], q))
            temporal = motion_cost(prior, q)
            score = observation_cost + float(motion_weight)*temporal + parent.cumulative_cost
            dt = timestamp_s-parent.timestamp_s
            rotation_velocity = _rotation_velocity(parent.q, q, dt)
            translation_velocity = (q[3:6]-parent.q[3:6])/dt
            layer_velocity = (q[6:8]-parent.q[6:8])/dt
            source = f"track:{parent_index}/candidate:{index}"
        else:
            score, temporal = observation_cost, 0.0
            rotation_velocity = np.zeros(3)
            translation_velocity = np.zeros(3)
            layer_velocity = np.zeros(2)
            source = f"cold/candidate:{index}"
        ranked.append((score, temporal, index, PoseBranch(
            q.copy(), timestamp_s, rotation_velocity, translation_velocity,
            layer_velocity, score, source)))
    ranked.sort(key=lambda item: (item[0], item[1], item[2]))
    # Reserve a tail for current-observation alternatives so a wrong, older
    # track cannot consume every branch merely by having history.
    keep = ranked[:max(0, max_branches-int(new_branch_reserve))]
    seen = {item[2] for item in keep}
    for item in ranked:
        if item[2] not in seen:
            keep.append(item)
            seen.add(item[2])
        if len(keep) >= max_branches:
            break
    return MultiPoseBelief(tuple(item[3] for item in keep), timestamp_s,
                            "TRACKING" if belief.branches else "INITIALIZED")
