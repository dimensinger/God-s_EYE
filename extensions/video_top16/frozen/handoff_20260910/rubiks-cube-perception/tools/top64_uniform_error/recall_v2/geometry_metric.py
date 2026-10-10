"""Exact GT keypoint bottleneck diagnostic (GTR-v1 section 1.3).

For a candidate pose this module answers one question: how far is its *full*
projected keypoint set from the ground-truth full projection, under a
minimum-maximum one-to-one matching?

    d_class(P, Q) = min_pi max_j ||P_j - Q_pi(j)||_2
    e_gt(c)       = max(d_corner, d_center)
    e_gt_top64    = min over the emitted candidates of e_gt(c)

``e_gt_top64`` keeps its name for continuity with the P1 evidence, but it means
"minimum over the whole candidate pool" and is reported as ``e_gt_pool`` too: the
pool size is a config value (16 since 2026-09-17, 64 before), not a property of
this metric.

Three things this module deliberately does *not* do, because section 1.3 names
them as the ways the previous diagnostic went wrong:

* no greedy nearest-neighbour average (``evaluate_geometric._greedy_match``),
  which is order-dependent and can average a catastrophic pair away;
* no "average Euclidean error" reported as a maximum;
* no min-sum Hungarian whose largest pair is then quoted as the bottleneck --
  ``linear_sum_assignment`` minimises total cost, and for ``[[0, 4], [4, 7]]``
  it returns 7 where the true bottleneck is 4.

``greedy_mean_distance`` and ``min_sum_max_distance`` are kept here only so the
J03/J04 counterexample tests have the real legacy implementations to compare
against.  They must never be used as the referee.

This is a *diagnostic*.  It includes occluded points, so it covers geometry
beyond the visible-surface task; section 1.3 is explicit that it does not
replace the visible white-model IoU acceptance in ``iou_layer``.
"""
from __future__ import annotations

import cv2
import numpy as np

from core.utils.cube_model import CENTERS_3D, get_dynamic_corners

# The frozen solver always reports axis "z" (solver.py).  The generator can emit
# x/y/z, but those are the same physical configuration described in another
# frame, so a candidate is always projected canonically.
SOLVER_AXIS = "z"

# Float slack when comparing a distance against a search threshold.  Section 4
# requires these to be fixed before the tests run, not relaxed to make a test
# pass; they live here and in judge_contract.json.
BOTTLENECK_TOLERANCE = 1e-9
ORTHONORMAL_ATOL = 1e-8
DEPTH_ATOL = 1e-9


def _points(value) -> np.ndarray:
    array = np.asarray(value, dtype=np.float64)
    return array.reshape(-1, 2)


def _feasible(distances: np.ndarray, threshold: float,
              tolerance: float = BOTTLENECK_TOLERANCE) -> bool:
    """Can every row of ``distances`` be matched to a distinct column <= threshold?

    Kuhn's augmenting-path search.  The point counts here are 8 and 6, so the
    O(V*E) bound is irrelevant next to being obviously correct.
    """
    allowed = distances <= threshold + tolerance
    row_count, column_count = distances.shape
    owner = [-1] * column_count

    def augment(row: int, seen: list[bool]) -> bool:
        for column in range(column_count):
            if allowed[row, column] and not seen[column]:
                seen[column] = True
                if owner[column] == -1 or augment(owner[column], seen):
                    owner[column] = row
                    return True
        return False

    for row in range(row_count):
        if not augment(row, [False] * column_count):
            return False
    return True


def bottleneck_from_cost_matrix(distances) -> float:
    """Exact min-max one-to-one matching on a cost matrix, or ``inf``.

    The optimum is always one of the matrix entries, so it is found by
    bisecting over the sorted unique values and testing feasibility.  That makes
    the result exact rather than a search with a step size.
    """
    D = np.asarray(distances, dtype=np.float64)
    if D.size == 0:
        return 0.0
    if D.ndim != 2 or D.shape[0] > D.shape[1]:
        # More rows than columns: some row cannot be matched one-to-one.
        return float("inf")
    if not np.isfinite(D).all():
        return float("inf")
    values = np.unique(D)
    low, high = 0, len(values) - 1
    if not _feasible(D, float(values[high])):
        return float("inf")
    while low < high:
        middle = (low + high) // 2
        if _feasible(D, float(values[middle])):
            high = middle
        else:
            low = middle + 1
    return float(values[low])


def bottleneck_matching_distance(points, targets) -> float:
    """Exact min-max one-to-one matching distance between two point sets.

    Infeasible means ``len(points) > len(targets)`` -- some point cannot be
    matched one-to-one -- or a non-finite distance.  Both return ``inf`` so the
    caller fails the candidate instead of silently scoring a partial match.
    """
    P = _points(points)
    Q = _points(targets)
    if len(P) == 0 and len(Q) == 0:
        return 0.0
    if len(P) == 0 or len(Q) == 0:
        return float("inf")
    if len(P) > len(Q):
        return float("inf")
    distances = np.linalg.norm(P[:, None, :] - Q[None, :, :], axis=2)
    return bottleneck_from_cost_matrix(distances)


def greedy_mean_distance(points, targets) -> float:
    """LEGACY metric -- kept for the J03 counterexample, never the referee.

    A verbatim copy of ``evaluate_geometric._greedy_match``: walk ``points`` in
    order, each takes its nearest still-unused target, return the *mean*.  Row
    order changes the answer, and a mean hides one large residual behind other
    good points (J05).
    """
    A = _points(points)
    B = _points(targets)
    if len(A) == 0 or len(B) == 0:
        return float("inf")
    used = np.zeros(len(B), bool)
    total = 0.0
    for a in A:
        d = np.linalg.norm(B - a, axis=1)
        d[used] = np.inf
        j = int(np.argmin(d))
        total += d[j]
        used[j] = True
    return total / len(A)


def min_sum_max_from_cost_matrix(distances) -> float:
    """Min-sum assignment on a cost matrix, then read off its largest pair.

    Section 1.3 forbids presenting this as a minimax match: SciPy's
    ``linear_sum_assignment`` minimises the *total* cost, and the maximum of
    that solution can exceed the true bottleneck (J04).  Rows are padded out
    with zero-cost dummy columns when the matrix is not square.
    """
    D = np.asarray(distances, dtype=np.float64)
    if D.size == 0:
        return 0.0
    if D.ndim != 2:
        raise ValueError("cost matrix must be 2-D")
    from scipy.optimize import linear_sum_assignment

    n, m = D.shape
    size = max(n, m)
    cost = np.zeros((size, size), dtype=np.float64)
    cost[:n, :m] = D
    rows, columns = linear_sum_assignment(cost)
    paired = [cost[r, c] for r, c in zip(rows, columns) if r < n and c < m]
    return float(max(paired)) if paired else 0.0


def min_sum_max_distance(points, targets) -> float:
    """``min_sum_max_from_cost_matrix`` on the Euclidean distances of two sets."""
    A = _points(points)
    B = _points(targets)
    if len(A) == 0 or len(B) == 0:
        return float("inf")
    return min_sum_max_from_cost_matrix(
        np.linalg.norm(A[:, None, :] - B[None, :, :], axis=2))


# --------------------------------------------------------------------------
# Actual projection model for a candidate pose
# --------------------------------------------------------------------------

def rotation_from_rvec(rvec) -> np.ndarray:
    return cv2.Rodrigues(np.asarray(rvec, dtype=np.float64).reshape(3, 1))[0]


def is_proper_rotation(rotation) -> bool:
    """True only for an orthonormal matrix with determinant +1.

    A reflection has det -1 and must not pass (J10).  ``cv2.Rodrigues`` always
    returns a proper rotation, so this only bites when a candidate supplies a
    matrix directly -- which is exactly the case worth guarding.
    """
    matrix = np.asarray(rotation, dtype=np.float64).reshape(3, 3)
    if not np.isfinite(matrix).all():
        return False
    if not np.allclose(matrix.T @ matrix, np.eye(3), atol=ORTHONORMAL_ATOL):
        return False
    return bool(np.linalg.det(matrix) > 0.0)


def candidate_model_points(theta1_deg: float, theta2_deg: float) -> np.ndarray:
    """The 14 model-space points a candidate claims: 8 corners then 6 centres."""
    corners = get_dynamic_corners(SOLVER_AXIS, float(theta1_deg), float(theta2_deg))
    return np.vstack([np.asarray(corners, dtype=np.float64),
                      np.asarray(CENTERS_3D, dtype=np.float64)])


def camera_depths(rvec, tvec, theta1_deg: float, theta2_deg: float) -> np.ndarray:
    """Per-point depth along the camera axis, using the real projection model.

    Section 4 requires the in-front-of-camera test to use the actual projection
    model rather than only ``t_z > 0``: the cube spans 3 units, so a positive
    translation z says nothing about whether the far corners are behind the
    image plane.
    """
    rotation = rotation_from_rvec(rvec)
    translation = np.asarray(tvec, dtype=np.float64).reshape(3)
    points = candidate_model_points(theta1_deg, theta2_deg)
    return (rotation @ points.T).T[:, 2] + translation[2]


def project_candidate(rvec, tvec, theta1_deg: float, theta2_deg: float, K):
    """Project a candidate's 8 corners and 6 centres with the pinhole model."""
    rotation = np.asarray(rvec, dtype=np.float64).reshape(3, 1)
    translation = np.asarray(tvec, dtype=np.float64).reshape(3, 1)
    matrix = np.asarray(K, dtype=np.float64)
    corners = get_dynamic_corners(SOLVER_AXIS, float(theta1_deg), float(theta2_deg))
    corner_xy, _ = cv2.projectPoints(
        np.asarray(corners, dtype=np.float64), rotation, translation, matrix, None)
    center_xy, _ = cv2.projectPoints(
        np.asarray(CENTERS_3D, dtype=np.float64), rotation, translation, matrix, None)
    return corner_xy.reshape(-1, 2), center_xy.reshape(-1, 2)


def candidate_geometry_state(candidate, K) -> dict:
    """Validity and projection for one candidate record, without any GT access.

    Returns ``valid`` plus the reason it failed, so a downstream summary can say
    *why* a candidate was excluded instead of quietly shrinking a denominator
    (J09).  A non-finite pose, an improper rotation, a point behind the camera
    or an unprojectable state all fail here regardless of how well it fits the
    observations.
    """
    try:
        rvec = np.asarray(candidate["rvec"], dtype=np.float64).reshape(3)
        tvec = np.asarray(candidate["tvec"], dtype=np.float64).reshape(3)
        theta1 = float(candidate["theta1_deg"])
        theta2 = float(candidate["theta2_deg"])
    except (KeyError, TypeError, ValueError) as error:
        return {"valid": False, "reason": "MALFORMED_CANDIDATE", "detail": str(error)}
    if not (np.isfinite(rvec).all() and np.isfinite(tvec).all()
            and np.isfinite(theta1) and np.isfinite(theta2)):
        return {"valid": False, "reason": "NON_FINITE_POSE"}
    if not is_proper_rotation(rotation_from_rvec(rvec)):
        return {"valid": False, "reason": "IMPROPER_ROTATION"}
    depths = camera_depths(rvec, tvec, theta1, theta2)
    if not np.isfinite(depths).all():
        return {"valid": False, "reason": "NON_FINITE_DEPTH"}
    if not (depths > DEPTH_ATOL).all():
        return {"valid": False, "reason": "POINT_BEHIND_CAMERA",
                "min_depth": float(depths.min())}
    corners, centers = project_candidate(rvec, tvec, theta1, theta2, K)
    return {"valid": True, "reason": None, "corners_xy": corners,
            "centers_xy": centers, "min_depth": float(depths.min())}


def gt_keypoint_error(corners_pred, centers_pred, gt_corners, gt_centers) -> dict:
    """``e_gt`` for one candidate, with the two class terms kept visible."""
    d_corner = bottleneck_matching_distance(corners_pred, gt_corners)
    d_center = bottleneck_matching_distance(centers_pred, gt_centers)
    return {"e_gt": max(d_corner, d_center),
            "corner_bottleneck_px": d_corner,
            "center_bottleneck_px": d_center}


def frame_gt_keypoint_error(candidates, gt_corners, gt_centers, K) -> dict:
    """Per-candidate ``e_gt`` plus the pool minimum, for one frame.

    Candidate aggregation is the minimum over the pool (section 1.3:
    ``e_gt_top64 = min_c e_gt(c)``); class aggregation inside each candidate is
    the maximum of the corner and centre terms.  ``e_gt_pool`` is the same number
    under the slot-count-neutral name.
    """
    gt_corners = _points(gt_corners)
    gt_centers = _points(gt_centers)
    per_candidate = []
    best = float("inf")
    best_index = None
    for index, candidate in enumerate(candidates):
        state = candidate_geometry_state(candidate, K)
        if not state["valid"]:
            per_candidate.append({"index": index, "e_gt": float("inf"),
                                  "invalid_reason": state["reason"]})
            continue
        errors = gt_keypoint_error(state["corners_xy"], state["centers_xy"],
                                   gt_corners, gt_centers)
        per_candidate.append({"index": index, **errors, "invalid_reason": None})
        if errors["e_gt"] < best:
            best = errors["e_gt"]
            best_index = index
    thresholds = {}
    for radius in (1.0, 3.0, 5.0):
        thresholds[f"le_{radius:g}px"] = bool(best <= radius)
    return {"e_gt_top64": best, "e_gt_pool": best, "best_candidate_index": best_index,
            "per_candidate": per_candidate, "thresholds": thresholds}
