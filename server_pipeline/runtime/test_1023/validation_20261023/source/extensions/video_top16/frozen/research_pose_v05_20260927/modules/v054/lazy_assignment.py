"""Exact selection from a fixed coarse pool with fewer Hungarian solves.

The relaxed row minima are admissible lower bounds for the reference
one-to-one assignment. This module changes only the ordering in which exact
assignments are evaluated, never the reference assignment objective.
"""

from __future__ import annotations

import heapq
import time
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

from tools.pose_speedup_v01.surface_guard import SurfaceGuard
from tools.pose_speedup_v041.common import CONFIG, read
from tools.pose_speedup_v041.geometry import anchors, normalize_rays, project, to_camera, visible
from tools.pose_speedup_v041.refine import candidate, in_distance_domain, input_points, rho


def reference_cost_matrix(uv, visibility, data):
    """The matrix in v0.4.1 refine.assign, including dummy columns."""
    n = len(data["xy"])
    distance = np.linalg.norm(data["xy"][:, None] - uv[None], axis=-1)
    compatible = data["kind"][:, None] == (np.arange(14) >= 8)[None, :]
    good = compatible & visibility[None, :] & (distance <= 40.0)
    cost = np.full((n, 14 + n), 1e6)
    cost[:, :14] = np.where(good, rho(distance) * data["weight"][:, None], 1e6)
    cost[np.arange(n), 14 + np.arange(n)] = rho(20.0) * data["weight"]
    return cost


def lower_bound(cost):
    """Relax the unique predicted-point constraint, with numerical slack."""
    if cost.ndim != 2 or not len(cost):
        raise ValueError("A nonempty reference cost matrix is required")
    value = float(np.min(cost, axis=1).sum() / len(cost))
    # The cost matrix and all exact solves use the same float64 values. The
    # slack also covers summation order at a near-tie; it can only cause extra
    # exact solves, never an unsafe early decision.
    return float(np.nextafter(value - 1e-10 * max(1.0, abs(value)), -np.inf))


def lower_bounds_batch(uv, visibility, data):
    """One vectorized admissible row-minimum score per cached template.

    Huber cost increases with pixel distance, so only each row's nearest
    visible point of the same type can improve over its unmatched option.
    Numerical slack covers the cached-ray reprojection rounding seen in the
    v0.5.2 audit. Boundary-sensitive rows are handled separately by the caller.
    """
    uv = np.asarray(uv, float)
    visibility = np.asarray(visibility, bool)
    if uv.ndim != 3 or uv.shape[1:] != (14, 2) or visibility.shape != uv.shape[:2]:
        raise ValueError("Expected [templates, 14, 2] pixels and matching visibility")
    n = len(data["xy"])
    if not n:
        raise ValueError("At least one observed point is required")
    total = np.zeros(len(uv), dtype=float)
    for point, kind, weight in zip(data["xy"], data["kind"], data["weight"]):
        begin, end = (0, 8) if kind == 0 else (8, 14)
        distance = np.linalg.norm(uv[:, begin:end] - point, axis=-1)
        nearest = np.min(np.where(visibility[:, begin:end], distance, np.inf), axis=1)
        total += np.minimum(rho(nearest), rho(20.0)) * weight
    value = total / n
    return value - 1e-7 * np.maximum(1.0, np.abs(value))


def exact_assignment(cost):
    row, col = linear_sum_assignment(cost)
    slots = np.full(len(cost), -1, int)
    slots[row[col < 14]] = col[col < 14]
    return float(cost[row, col].sum() / max(len(cost), 1)), slots, int((slots >= 0).sum())


def different_enough(q, kept):
    """Same comparison and order as reference coverage.select_B."""
    return not any(
        np.linalg.norm(q[6:] - row[2][6:]) < np.radians(7.5)
        and np.linalg.norm(q[:3] - row[2][:3]) < np.radians(10)
        and np.linalg.norm(q[3:6] - row[2][3:6]) / max(np.linalg.norm(q[3:6]), 1) < .03
        for row in kept
    )


def lazy_rank(items, exact_fn, *, limit=16):
    """Return the reference-sorted distinct rows.

    items are (admissible_bound, template_id, payload). The exact callback
    returns (score, support, q). A confirmed exact heap head precedes every
    remaining true score under the same (score, template_id) sorting key.
    """
    queue = [(float(bound), int(index), 0, payload)
             for bound, index, payload in items]
    heapq.heapify(queue)
    kept = []
    counts = dict(lower_bounds=len(queue), exact_assignments=0,
                  exact_supported=0, similarity_skips=0, confirmed=0)
    while queue and len(kept) < limit:
        priority, index, exact, payload = heapq.heappop(queue)
        if not exact:
            score, support, q = exact_fn(payload)
            counts["exact_assignments"] += 1
            if support:
                counts["exact_supported"] += 1
                if not np.isfinite(score):
                    raise ValueError("Reference assignment returned a nonfinite score")
                heapq.heappush(queue, (float(score), index, 1, q))
            continue
        counts["confirmed"] += 1
        q = payload
        if different_enough(q, kept):
            kept.append((priority, index, q))
        else:
            counts["similarity_skips"] += 1
    counts["remaining_lower_or_exact"] = len(queue)
    return kept, counts


def select_pool_lazy(pool, core, data, anchor, cfg, *, prepared=None,
                     statistics=None, audit_bounds=None):
    """Select from precisely the original 4096-member coarse pool.

    An optional prepared mapping keyed by template id may supply (uv, mask,
    fallback). The caller must have separately proven its equality to the
    reference projection and visibility; fallback items use reference math.
    The default path always computes reference geometry.
    """
    started = time.perf_counter()
    guard = SurfaceGuard()
    items = []
    invalid = 0
    for _, index in pool:
        q = to_camera(core[index], anchor, data["K"])
        if not in_distance_domain(q, cfg) or not guard.valid(candidate(q), "B_reference"):
            invalid += 1
            continue
        cached = None if prepared is None else prepared.get(int(index))
        if cached is not None and not cached[2]:
            uv, mask = cached[:2]
        else:
            uv, _ = project(q, data["K"])
            mask = visible(q, data["K"], data["image"])
        cost = reference_cost_matrix(uv, mask, data)
        items.append((lower_bound(cost), int(index), (cost, q)))
    bound_ms = (time.perf_counter() - started) * 1000

    def solve(payload):
        cost, q = payload
        score, _, support = exact_assignment(cost)
        return score, support, q

    started = time.perf_counter()
    kept, counts = lazy_rank(items, solve)
    if audit_bounds is not None:
        for bound, index, (cost, _) in items:
            exact, _, support = exact_assignment(cost)
            if bound > exact:
                raise AssertionError(f"Template {index}: lower bound {bound} > exact {exact}")
            audit_bounds.append((index, bound, exact, support))
    counts.update(pool=len(pool), invalid=invalid, bound_ms=bound_ms,
                  queue_ms=(time.perf_counter() - started) * 1000)
    if statistics is not None:
        statistics.update(counts)
    return kept, counts


def select_pool_lazy_vectorized(pool, core, xy, mask, data, anchor, cfg,
                                *, statistics=None, audit_bounds=None):
    """v0.5.4 version 2: batch lower bounds, exact assignment only on demand.

    This consumes the same pool interface as v0.5.3 and the prepared geometry
    format of v0.5.2. It uses reference project/visible/assign for candidates
    with a cached-projection boundary flag or whenever exact scoring is needed.
    """
    from modules.v052.geometry_cache import projected_initial
    from tools.pose_speedup_v041.refine import assign

    start = time.perf_counter()
    indices = np.asarray([int(index) for _, index in pool], dtype=int)
    uv, visibility, fallback = projected_initial(
        xy[indices], mask[indices], anchor, data["K"], data["image"])
    bounds = lower_bounds_batch(uv, visibility, data)
    bounds[fallback] = -np.inf
    bound_ms = (time.perf_counter() - start) * 1000
    guard = SurfaceGuard()
    exact_calls = 0
    invalid = 0

    def solve(row):
        nonlocal exact_calls, invalid
        index = indices[row]
        q = to_camera(core[index], anchor, data["K"])
        if not in_distance_domain(q, cfg) or not guard.valid(candidate(q), "B_reference"):
            invalid += 1
            return float("inf"), 0, q
        score, _, support = assign(q, data)
        exact_calls += 1
        if np.isfinite(bounds[row]) and bounds[row] > score:
            raise AssertionError(f"Template {index}: bound {bounds[row]} > exact {score}")
        return score, support, q

    start = time.perf_counter()
    kept, counts = lazy_rank(((bounds[row], indices[row], row)
                              for row in range(len(indices))), solve)
    if audit_bounds is not None:
        for row, index in enumerate(indices):
            q = to_camera(core[index], anchor, data["K"])
            if not in_distance_domain(q, cfg) or not guard.valid(candidate(q), "B_reference"):
                continue
            score, _, support = assign(q, data)
            if np.isfinite(bounds[row]) and bounds[row] > score:
                raise AssertionError(f"Template {index}: bound {bounds[row]} > exact {score}")
            audit_bounds.append((int(index), float(bounds[row]), score, support))
    counts.update(pool=len(pool), bound_ms=bound_ms,
                  queue_ms=(time.perf_counter() - start) * 1000,
                  fallback_rows=int(fallback.sum()),
                  exact_reference_calls=exact_calls, invalid_popped=invalid)
    if statistics is not None:
        statistics.update(counts)
    return kept, counts


def reference_coarse_pool(data, anchor, core, xy, mask, cfg):
    """Literal R0 coarse search, isolated for reproducible v0.5.4 trials."""
    normalized = normalize_rays(data["xy"], anchor, data["K"])
    quota = cfg["retrieval"]["reference_pool"]
    winners = []
    for start in range(0, len(core), 8192):
        stop = min(start + 8192, len(core))
        coords = xy[start:stop]
        valid = mask[start:stop]
        loss = np.zeros(stop - start)
        for point, kind in zip(normalized, data["kind"]):
            begin, end = (0, 8) if kind == 0 else (8, 14)
            dist = np.linalg.norm(coords[:, begin:end] - point, axis=-1)
            dist = np.where(valid[:, begin:end], dist, np.inf)
            loss += np.minimum(np.min(dist, axis=1) * data["K"][0, 0], 20.0)
        domain = ((core[start:stop, 3] >= cfg["distance_range"][0] - 1e-10)
                  & (core[start:stop, 3] <= cfg["distance_range"][1] + 1e-10))
        loss = np.where(domain, loss, np.inf)
        keep = np.argsort(loss, kind="stable")[:min(quota, len(loss))]
        winners.extend((float(loss[j]), start + int(j))
                       for j in keep if np.isfinite(loss[j]))
    winners.sort()
    return winners[:quota]


def select_B_lazy(observation, library: Path, *, config_path=CONFIG,
                  statistics=None, audit_bounds=None):
    """Standalone observation-only adapter for comparison with R0."""
    data, state = input_points(observation)
    if state in ("NO_ROI", "UNSUPPORTED_ROI_COUNT", "INVALID_ROI", "NO_OBSERVATIONS"):
        return [], dict(gt_assisted=False, reason=state, pool=0, scan_items=0)
    cfg = read(config_path)
    anchor = anchors(observation["observed_rois"][0]["roi"])[0]
    xy = np.load(library / "xy.npy", mmap_mode="r")
    mask = np.load(library / "mask.npy", mmap_mode="r")
    core = np.load(library / "core.npy", mmap_mode="r")
    pool = reference_coarse_pool(data, anchor, core, xy, mask, cfg)
    kept, counts = select_pool_lazy(pool, core, data, anchor, cfg,
                                    statistics=statistics, audit_bounds=audit_bounds)
    return [row[2] for row in kept], dict(
        gt_assisted=False, pool=len(pool), scan_items=len(core),
        valid_scored=None, exact_scored=counts["exact_assignments"],
        template_ids=[int(row[1]) for row in kept], anchor_count=1,
        limited_reference_not_global_optimum=True)


def select_B_lazy_vectorized(observation, library: Path, *, config_path=CONFIG,
                             statistics=None, audit_bounds=None):
    """Standalone v2 comparison; downstream can call select_pool_lazy_vectorized."""
    data, state = input_points(observation)
    if state in ("NO_ROI", "UNSUPPORTED_ROI_COUNT", "INVALID_ROI", "NO_OBSERVATIONS"):
        return [], dict(gt_assisted=False, reason=state, pool=0, scan_items=0)
    cfg = read(config_path)
    anchor = anchors(observation["observed_rois"][0]["roi"])[0]
    xy = np.load(library / "xy.npy", mmap_mode="r")
    mask = np.load(library / "mask.npy", mmap_mode="r")
    core = np.load(library / "core.npy", mmap_mode="r")
    pool = reference_coarse_pool(data, anchor, core, xy, mask, cfg)
    kept, counts = select_pool_lazy_vectorized(
        pool, core, xy, mask, data, anchor, cfg,
        statistics=statistics, audit_bounds=audit_bounds)
    return [row[2] for row in kept], dict(
        gt_assisted=False, pool=len(pool), scan_items=len(core),
        valid_scored=None, exact_scored=counts["exact_assignments"],
        template_ids=[int(row[1]) for row in kept], anchor_count=1,
        limited_reference_not_global_optimum=True)
