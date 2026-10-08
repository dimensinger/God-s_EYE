"""Compose separately validated selection stages without rescanning the library.

This module has no frame-id or ground-truth input. An option may be enabled in
the final configuration only after its own module has passed equivalence and
timing checks. R0 remains available through the baseline adapter.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from time import perf_counter

import numpy as np

from tools.pose_speedup_v05.baseline import Context, prepare_legacy_config


@dataclass(frozen=True)
class SelectionOptions:
    lookup: bool = False
    geometry_cache: bool = False
    lazy_assignment: bool = False


def _rank_prepared_lazy(prepared: dict, statistics: dict | None = None):
    """Use v0.5.4 bounds with every v0.5.2 visibility/half-turn fallback.

    A fallback row gets a negative-infinite lower bound, so the heap must
    examine it exactly. This avoids discarding a valid start at a numerical
    rotation boundary. Exact matching always uses the old 3-D geometry.
    """
    from time import perf_counter
    from modules.v054.lazy_assignment import lower_bounds_batch, lazy_rank
    from tools.pose_speedup_v01.surface_guard import SurfaceGuard
    from tools.pose_speedup_v041.geometry import to_camera
    from tools.pose_speedup_v041.refine import assign, candidate, in_distance_domain

    start = perf_counter()
    indices = prepared["indices"]
    core = prepared["core"]
    data = prepared["data"]
    anchor = prepared["anchor"]
    cfg = prepared["cfg"]
    bounds = lower_bounds_batch(prepared["uv"], prepared["visible"], data)
    bounds[prepared["needs_fallback"]] = -np.inf
    bound_ms = (perf_counter() - start) * 1000
    guard = SurfaceGuard()
    exact_calls = 0
    invalid = 0
    exact_ms = 0.0

    def solve(row):
        nonlocal exact_calls, invalid, exact_ms
        exact_start = perf_counter()
        template_id = int(indices[row])
        q = to_camera(core[template_id], anchor, data["K"])
        if not in_distance_domain(q, cfg) or not guard.valid(candidate(q), "B_reference"):
            invalid += 1
            exact_ms += (perf_counter() - exact_start) * 1000
            return float("inf"), 0, q
        score, _, support = assign(q, data)
        exact_calls += 1
        exact_ms += (perf_counter() - exact_start) * 1000
        if np.isfinite(bounds[row]) and bounds[row] > score + 1e-12:
            raise AssertionError(f"Template {template_id}: lower bound exceeds exact score")
        return score, support, q

    start = perf_counter()
    kept, counts = lazy_rank(((bounds[row], int(indices[row]), row)
                              for row in range(len(indices))), solve)
    queue_ms = (perf_counter() - start) * 1000
    counts.update(pool=len(indices), projection_ms=prepared["projection_ms"],
                  bound_ms=bound_ms, queue_ms=queue_ms,
                  exact_ms=exact_ms, heap_ms=queue_ms-exact_ms,
                  fallback_rows=int(np.count_nonzero(prepared["needs_fallback"])),
                  exact_reference_calls=exact_calls, invalid_popped=invalid)
    if statistics is not None:
        statistics.update(counts)
    return kept, counts


def select_composed(observation: dict, context: Context, options: SelectionOptions,
                    *, index=None, statistics: dict | None = None):
    """Return the original 16-start schema using one coarse pool and one ranker.

    All combinations share one ordered coarse pool. Cached projection is
    prepared once, and its boundary fallback flags reach the lazy ranker.
    """
    prepare_legacy_config()
    from tools.pose_speedup_v041.common import read
    from tools.pose_speedup_v041.geometry import anchors, normalize_rays
    from tools.pose_speedup_v041.refine import input_points
    from modules.v054.lazy_assignment import reference_coarse_pool

    if options.lookup and index is None:
        raise ValueError("A prebuilt ReverseLookupIndex is required")
    if index is not None and Path(index.library).resolve() != context.library.resolve():
        raise ValueError("Index and frozen library differ")
    if not (options.lookup or options.geometry_cache or options.lazy_assignment):
        from tools.pose_speedup_v05.baseline import select
        return select(observation, context)
    if options.lookup and not (options.geometry_cache or options.lazy_assignment):
        from tools.pose_speedup_v05.lookup_v053 import select_B_indexed
        return select_B_indexed(observation, index)
    if options.geometry_cache and not (options.lookup or options.lazy_assignment):
        from modules.v052.geometry_cache import select_B_cached
        return select_B_cached(observation, context.library, config_path=context.config,
                               statistics=statistics)
    if options.lazy_assignment and not (options.lookup or options.geometry_cache):
        from modules.v054.lazy_assignment import select_B_lazy_vectorized
        return select_B_lazy_vectorized(observation, context.library,
                                        config_path=context.config,
                                        statistics=statistics)
    data, state = input_points(observation)
    if state in ("NO_ROI", "UNSUPPORTED_ROI_COUNT", "INVALID_ROI", "NO_OBSERVATIONS"):
        return [], dict(gt_assisted=False, reason=state, pool=0, scan_items=0)

    cfg = read(context.config)
    anchor = anchors(observation["observed_rois"][0]["roi"])[0]
    coarse_start = perf_counter()
    if options.lookup:
        normalized = normalize_rays(data["xy"], anchor, data["K"])
        pool, lookup_stats = index.query(normalized, data["kind"],
                                         data["K"][0, 0], cfg["retrieval"]["reference_pool"])
        core = index.core
    else:
        core = np.load(context.library / "core.npy", mmap_mode="r")
        xy = np.load(context.library / "xy.npy", mmap_mode="r")
        mask = np.load(context.library / "mask.npy", mmap_mode="r")
        pool = reference_coarse_pool(data, anchor, core, xy, mask, cfg)
        lookup_stats = None
    coarse_ms = (perf_counter() - coarse_start) * 1000

    from modules.v052.geometry_cache import prepare_pool_cached, rank_pool_cached
    prepare_start = perf_counter()
    prepared = prepare_pool_cached(observation, context.library, pool,
                                   config_path=context.config)
    prepare_ms = (perf_counter() - prepare_start) * 1000
    if prepared is None:
        raise AssertionError("Prepared pool disappeared after valid input check")
    counts = {}
    counts.update(coarse_pool_ms=coarse_ms, prepare_pool_ms=prepare_ms)
    if not options.lazy_assignment:
        starts, selection = rank_pool_cached(observation, context.library, pool,
                                              config_path=context.config,
                                              prepared=prepared, statistics=counts)
        if statistics is not None:
            statistics.update(counts)
            if lookup_stats is not None:
                statistics["lookup"] = lookup_stats
        return starts, selection
    kept, _ = _rank_prepared_lazy(prepared, counts)
    if statistics is not None:
        statistics.update(counts)
        if lookup_stats is not None:
            statistics["lookup"] = lookup_stats
    return [row[2] for row in kept], dict(
        gt_assisted=False, pool=len(pool), scan_items=len(core),
        valid_scored=None, exact_scored=counts["exact_assignments"],
        template_ids=[int(row[1]) for row in kept], anchor_count=1,
        limited_reference_not_global_optimum=True,
    )
