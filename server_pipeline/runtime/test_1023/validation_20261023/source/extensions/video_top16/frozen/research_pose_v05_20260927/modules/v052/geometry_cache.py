"""Reuse the frozen library's exact initial-template rays and self visibility.

This only applies to library starts after the shared camera-ray rotation.
Optimized states still need the reference geometry/visibility calculation.
"""

from pathlib import Path
import time

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial.transform import Rotation

from core.metrics.facelet_geometry import build_facelet_geometry
from tools.pose_speedup_v01.surface_guard import SurfaceGuard
from tools.pose_speedup_v041.common import CONFIG, read
from tools.pose_speedup_v041.geometry import (anchors, normalize_rays, project,
                                              ray_rotation, to_camera,
                                              visible as reference_visible)
from tools.pose_speedup_v041.refine import (
    assign as reference_assign,
    candidate,
    in_distance_domain,
    input_points,
    rho,
)


_CORNERS = build_facelet_geometry(active_axis="z").corners_model.reshape(-1, 3)
MAX_MODEL_RADIUS = float(np.linalg.norm(_CORNERS, axis=1).max())
DEPTH_MARGIN = 1e-6
IMAGE_MARGIN = 1e-8
HALF_TURN_MARGIN = 1e-3


def projected_initial(xy, mask, anchor, K, image):
    """Project cached rays for a common camera-ray rotation.

    The library's hidden coordinates are placeholders and remain masked.
    Boundary-near candidates are flagged for exact reference recalculation.
    """
    Q = ray_rotation(anchor, K)
    rays = np.concatenate((np.asarray(xy), np.ones((*xy.shape[:-1], 1))), axis=-1)
    h = rays @ Q @ np.asarray(K).T
    uv = h[..., :2] / h[..., 2, None]
    inside = (
        (h[..., 2] > 0)
        & (uv[..., 0] >= 0)
        & (uv[..., 0] < image[0])
        & (uv[..., 1] >= 0)
        & (uv[..., 1] < image[1])
    )
    visible = np.asarray(mask, bool) & inside
    boundary = (
        ~np.isfinite(uv).all(axis=-1)
        | (np.abs(h[..., 2]) <= DEPTH_MARGIN)
        | (np.abs(uv[..., 0]) <= IMAGE_MARGIN)
        | (np.abs(uv[..., 0] - image[0]) <= IMAGE_MARGIN)
        | (np.abs(uv[..., 1]) <= IMAGE_MARGIN)
        | (np.abs(uv[..., 1] - image[1]) <= IMAGE_MARGIN)
    )
    needs_fallback = np.any(boundary & np.asarray(mask, bool), axis=-1)
    return uv, visible, needs_fallback


def half_turn_fallback(core_rows, anchor, K):
    """Flag the legacy Rodrigues near-pi branch, which loses matrix precision."""
    if not len(core_rows):
        return np.zeros(0, bool)
    Q = ray_rotation(anchor, K)
    composed = Rotation.from_matrix(Q.T) * Rotation.from_rotvec(np.asarray(core_rows)[:, :3])
    return np.abs(np.pi - composed.magnitude()) <= HALF_TURN_MARGIN


def assign_cached(uv, visible, data):
    n = len(data["xy"])
    distance = np.linalg.norm(data["xy"][:, None] - uv[None], axis=-1)
    compatible = data["kind"][:, None] == (np.arange(14) >= 8)[None, :]
    good = compatible & visible[None, :] & (distance <= 40.0)
    cost = np.full((n, 14 + n), 1e6)
    cost[:, :14] = np.where(good, rho(distance) * data["weight"][:, None], 1e6)
    cost[np.arange(n), 14 + np.arange(n)] = rho(20.0) * data["weight"]
    row, col = linear_sum_assignment(cost)
    slots = np.full(n, -1, int)
    slots[row[col < 14]] = col[col < 14]
    return float(cost[row, col].sum() / max(n, 1)), slots, int((slots >= 0).sum())


def valid_initial(q, guard):
    """A sufficient positive-depth bound; otherwise run the exact guard."""
    if q.shape != (8,) or not np.isfinite(q).all():
        return False, True
    if q[5] > MAX_MODEL_RADIUS + DEPTH_MARGIN:
        return True, False
    return guard.valid(candidate(q), "B_reference"), True


def prepare_pool_cached(observation, library: Path, pool, *, config_path=CONFIG):
    """Prepare reusable arrays for v0.5.4 without repeating the full-library scan.

    ``pool`` is the original coarse stage's ordered ``(cheap_score, template_id)``
    sequence (normally 4096 entries).  The returned arrays follow pool order.
    """
    data, state = input_points(observation)
    if state in ("NO_ROI", "UNSUPPORTED_ROI_COUNT", "INVALID_ROI", "NO_OBSERVATIONS"):
        return None
    cfg = read(config_path)
    library = Path(library)
    core = np.load(library / "core.npy", mmap_mode="r")
    xy = np.load(library / "xy.npy", mmap_mode="r")
    mask = np.load(library / "mask.npy", mmap_mode="r")
    ordered = sorted(((float(score), int(index)) for score, index in pool),
                     key=lambda row: (row[0], row[1]))[:cfg["retrieval"]["reference_pool"]]
    indices = np.asarray([index for _, index in ordered], dtype=int)
    if len(indices) and (np.min(indices) < 0 or np.max(indices) >= len(core)):
        raise ValueError("Pool contains an out-of-range template ID")
    anchor = anchors(observation["observed_rois"][0]["roi"])[0]
    phase_start = time.perf_counter()
    uv, visible, needs_fallback = projected_initial(
        xy[indices], mask[indices], anchor, data["K"], data["image"]
    )
    needs_fallback |= half_turn_fallback(core[indices], anchor, data["K"])
    projection_ms = (time.perf_counter() - phase_start) * 1000
    return dict(pool=ordered, indices=indices, uv=uv, visible=visible,
                needs_fallback=needs_fallback, core=core, data=data,
                anchor=anchor, cfg=cfg, projection_ms=projection_ms)


def rank_pool_cached(observation, library: Path, pool, *, config_path=CONFIG,
                     statistics=None, audit_details=None, lazy_state=True, prepared=None):
    """Run only fine ranking and diversity selection for an external coarse pool.

    Returns the same ``(starts, selection)`` shape as ``select_B``.  This entry
    does not scan 294,912 templates.  ``prepared`` may come from
    ``prepare_pool_cached`` so another module can share its projected arrays.
    """
    if prepared is None:
        prepared = prepare_pool_cached(observation, library, pool, config_path=config_path)
    if prepared is None:
        _, state = input_points(observation)
        return [], dict(gt_assisted=False, reason=state, pool=0, scan_items=0)
    ordered = prepared["pool"]
    if len(ordered) != len(pool) or any((float(a), int(b)) != row
                                         for (a, b), row in zip(pool, ordered)):
        raise ValueError("Pool must be sorted as (coarse score, template ID) and retain its original length")
    indices = prepared["indices"]
    uv = prepared["uv"]
    visible = prepared["visible"]
    needs_fallback = prepared["needs_fallback"]
    core = prepared["core"]
    data = prepared["data"]
    anchor = prepared["anchor"]
    cfg = prepared["cfg"]
    if audit_details is not None:
        audit_details["pool"] = pool
        audit_details["pool_ids"] = indices
        audit_details["uv"] = uv
        audit_details["visible"] = visible
        audit_details["needs_fallback"] = needs_fallback

    guard = SurfaceGuard()
    scored = []
    counts = {"fast_depth": 0, "guard_fallback": 0, "visibility_fallback": 0,
              "pool": len(ordered), "materialized_states": 0}
    phase_start = time.perf_counter()
    Q = ray_rotation(anchor, data["K"])
    camera_z_fraction = float(Q[2, 2])
    if audit_details is not None:
        audit_details["scores"] = np.full(len(ordered), np.nan)
        audit_details["supports"] = np.zeros(len(ordered), int)
    for row, (_, index) in enumerate(ordered):
        core_row = core[index]
        q = None
        if lazy_state and (
            np.isfinite(core_row).all()
            and cfg["distance_range"][0] + 1e-8 < core_row[3] < cfg["distance_range"][1] - 1e-8
            and 3.0 * core_row[3] * camera_z_fraction > MAX_MODEL_RADIUS + DEPTH_MARGIN
        ):
            legal, checked = True, False
        else:
            q = to_camera(core_row, anchor, data["K"])
            counts["materialized_states"] += 1
            if not in_distance_domain(q, cfg):
                continue
            legal, checked = valid_initial(q, guard)
        counts["guard_fallback" if checked else "fast_depth"] += 1
        if not legal:
            continue
        if needs_fallback[row]:
            counts["visibility_fallback"] += 1
            if q is None:
                q = to_camera(core_row, anchor, data["K"])
                counts["materialized_states"] += 1
            score, _, support = reference_assign(q, data)
            if audit_details is not None:
                uv[row] = project(q, data["K"])[0]
                visible[row] = reference_visible(q, data["K"], data["image"])
        else:
            score, _, support = assign_cached(uv[row], visible[row], data)
        if audit_details is not None:
            audit_details["scores"][row] = score
            audit_details["supports"][row] = support
        if support:
            scored.append((score, index, q))
    scored.sort(key=lambda row: row[:2])
    fine_ms = (time.perf_counter() - phase_start) * 1000
    phase_start = time.perf_counter()
    kept = []
    for row in scored:
        q = row[2]
        if q is None:
            q = to_camera(core[row[1]], anchor, data["K"])
            counts["materialized_states"] += 1
            row = (row[0], row[1], q)
        if any(
            np.linalg.norm(q[6:] - r[2][6:]) < np.radians(7.5)
            and np.linalg.norm(q[:3] - r[2][:3]) < np.radians(10)
            and np.linalg.norm(q[3:6] - r[2][3:6]) / max(np.linalg.norm(q[3:6]), 1) < 0.03
            for r in kept
        ):
            continue
        kept.append(row)
        if len(kept) == 16:
            break
    if statistics is not None:
        statistics.update(counts)
        statistics.update(projection_ms=prepared["projection_ms"], fine_ms=fine_ms,
                          final_sort_ms=(time.perf_counter() - phase_start) * 1000)
    return [r[2] for r in kept], dict(
        gt_assisted=False,
        pool=len(ordered),
        scan_items=len(core),
        valid_scored=len(scored),
        template_ids=[int(r[1]) for r in kept],
        anchor_count=1,
        limited_reference_not_global_optimum=True,
    )


def select_B_cached(observation, library: Path, *, config_path=CONFIG, statistics=None,
                    audit_details=None, lazy_state=True):
    """Drop-in select_B replacement with the same 4096-member coarse pool."""
    data, state = input_points(observation)
    if state in ("NO_ROI", "UNSUPPORTED_ROI_COUNT", "INVALID_ROI", "NO_OBSERVATIONS"):
        return [], dict(gt_assisted=False, reason=state, pool=0, scan_items=0)

    cfg = read(config_path)
    anchor = anchors(observation["observed_rois"][0]["roi"])[0]
    normalized = normalize_rays(data["xy"], anchor, data["K"])
    xy = np.load(library / "xy.npy", mmap_mode="r")
    mask = np.load(library / "mask.npy", mmap_mode="r")
    core = np.load(library / "core.npy", mmap_mode="r")
    quota = cfg["retrieval"]["reference_pool"]
    winners = []
    phase_start = time.perf_counter()
    for start in range(0, len(core), 8192):
        stop = min(start + 8192, len(core))
        coords = xy[start:stop]
        valid = mask[start:stop]
        loss = np.zeros(stop - start)
        for p, kind in zip(normalized, data["kind"]):
            begin, end = (0, 8) if kind == 0 else (8, 14)
            dist = np.linalg.norm(coords[:, begin:end] - p, axis=-1)
            dist = np.where(valid[:, begin:end], dist, np.inf)
            loss += np.minimum(np.min(dist, axis=1) * data["K"][0, 0], 20.0)
        domain = (
            (core[start:stop, 3] >= cfg["distance_range"][0] - 1e-10)
            & (core[start:stop, 3] <= cfg["distance_range"][1] + 1e-10)
        )
        loss = np.where(domain, loss, np.inf)
        keep = np.argsort(loss, kind="stable")[: min(quota, len(loss))]
        winners.extend((float(loss[j]), start + int(j)) for j in keep if np.isfinite(loss[j]))
    winners.sort()
    pool = winners[:quota]
    coarse_ms = (time.perf_counter() - phase_start) * 1000
    phase_start = time.perf_counter()
    indices = np.asarray([index for _, index in pool], dtype=int)
    uv, visible, needs_fallback = projected_initial(
        xy[indices], mask[indices], anchor, data["K"], data["image"]
    )
    needs_fallback |= half_turn_fallback(core[indices], anchor, data["K"])
    projection_ms = (time.perf_counter() - phase_start) * 1000
    if audit_details is not None:
        audit_details["pool"] = pool
        audit_details["pool_ids"] = indices
        audit_details["uv"] = uv
        audit_details["visible"] = visible
        audit_details["needs_fallback"] = needs_fallback

    guard = SurfaceGuard()
    scored = []
    counts = {"fast_depth": 0, "guard_fallback": 0, "visibility_fallback": 0,
              "pool": len(pool), "materialized_states": 0}
    phase_start = time.perf_counter()
    Q = ray_rotation(anchor, data["K"])
    camera_z_fraction = float(Q[2, 2])
    if audit_details is not None:
        audit_details["scores"] = np.full(len(pool), np.nan)
        audit_details["supports"] = np.zeros(len(pool), int)
    for row, (_, index) in enumerate(pool):
        core_row = core[index]
        q = None
        if lazy_state and (
            np.isfinite(core_row).all()
            and cfg["distance_range"][0] + 1e-8 < core_row[3] < cfg["distance_range"][1] - 1e-8
            and 3.0 * core_row[3] * camera_z_fraction > MAX_MODEL_RADIUS + DEPTH_MARGIN
        ):
            legal, checked = True, False
        else:
            q = to_camera(core_row, anchor, data["K"])
            counts["materialized_states"] += 1
            if not in_distance_domain(q, cfg):
                continue
            legal, checked = valid_initial(q, guard)
        counts["guard_fallback" if checked else "fast_depth"] += 1
        if not legal:
            continue
        if needs_fallback[row]:
            counts["visibility_fallback"] += 1
            if q is None:
                q = to_camera(core_row, anchor, data["K"])
                counts["materialized_states"] += 1
            score, _, support = reference_assign(q, data)
            if audit_details is not None:
                uv[row] = project(q, data["K"])[0]
                visible[row] = reference_visible(q, data["K"], data["image"])
        else:
            score, _, support = assign_cached(uv[row], visible[row], data)
        if audit_details is not None:
            audit_details["scores"][row] = score
            audit_details["supports"][row] = support
        if support:
            scored.append((score, index, q))
    scored.sort(key=lambda row: row[:2])
    fine_ms = (time.perf_counter() - phase_start) * 1000
    phase_start = time.perf_counter()
    kept = []
    for row in scored:
        q = row[2]
        if q is None:
            q = to_camera(core[row[1]], anchor, data["K"])
            counts["materialized_states"] += 1
            row = (row[0], row[1], q)
        if any(
            np.linalg.norm(q[6:] - r[2][6:]) < np.radians(7.5)
            and np.linalg.norm(q[:3] - r[2][:3]) < np.radians(10)
            and np.linalg.norm(q[3:6] - r[2][3:6]) / max(np.linalg.norm(q[3:6]), 1) < 0.03
            for r in kept
        ):
            continue
        kept.append(row)
        if len(kept) == 16:
            break
    if statistics is not None:
        statistics.update(counts)
        statistics.update(coarse_ms=coarse_ms, projection_ms=projection_ms,
                          fine_ms=fine_ms, final_sort_ms=(time.perf_counter() - phase_start) * 1000)
    return [r[2] for r in kept], dict(
        gt_assisted=False,
        pool=len(pool),
        scan_items=len(core),
        valid_scored=len(scored),
        template_ids=[int(r[1]) for r in kept],
        anchor_count=1,
        limited_reference_not_global_optimum=True,
    )
