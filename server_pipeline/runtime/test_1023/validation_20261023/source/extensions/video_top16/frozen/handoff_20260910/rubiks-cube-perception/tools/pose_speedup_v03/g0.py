"""Bounded observation-only geometry search; no reference-solver fallback."""
from __future__ import annotations

import math
import time

import numpy as np

from tools.pose_joint_error.run_p3_baseline import (
    candidate_rank, geometry_duplicate, sub_observation,
)
from tools.pose_mixed_joint.mixed_initializers import generate_mixed
from tools.pose_mixed_joint.vertex_only import generate_vertex_only
from tools.pose_speedup_v01.surface_guard import SurfaceGuard
from tools.pose_speedup_v02 import layer_geometry, visibility_prepared


LIMITS = dict(systems=32, proposals=128, initial_checks=32,
              full_checks=128, refine_starts=4, final_candidates=16)


def observed_rois(record):
    boxes = record.get("observed_rois")
    if boxes is None:
        box = record.get("observed_roi_xyxy")
        boxes = [] if box is None else [dict(
            roi=box, points=dict(center=record.get("center_observations", []),
                                 vertex=record.get("vertex_observations", []))) ]
    return boxes


def clean_points(points):
    output = []
    for point in points:
        xy = np.asarray(point, dtype=float)
        if xy.shape == (2,) and np.isfinite(xy).all():
            output.append(xy.tolist())
    return output


def predict(record, limits=None):
    """Return legal checked candidates using one shared budget across every ROI."""
    started = time.perf_counter()
    limits = LIMITS if limits is None else limits
    if set(limits) != set(LIMITS) or any(not isinstance(v, int) or v < 0 for v in limits.values()):
        raise ValueError("Invalid geometry-search limits")
    remaining = dict(limits)
    all_candidates = []
    roi_runs = []
    guard = SurfaceGuard()
    total_points = 0
    with layer_geometry.enabled() as layers, visibility_prepared.enabled() as visibility:
        for index, box in enumerate(observed_rois(record)):
            sub = sub_observation(record, box)
            sub["vertices_xy"] = clean_points(sub["vertices_xy"])
            sub["centers_xy"] = clean_points(sub["centers_xy"])
            nv, nc = len(sub["vertices_xy"]), len(sub["centers_xy"])
            total_points += nv + nc
            branch = ("mixed" if (nc >= 2 and nc + nv >= 3) or (nc == 1 and nv >= 2)
                      else "vertex_only" if nc == 0 and nv >= 4 else "low_information")
            if branch == "low_information" or remaining["systems"] == 0 or remaining["proposals"] == 0 or remaining["initial_checks"] == 0:
                roi_runs.append(dict(roi_index=index, branch=branch, candidates=0,
                                     reason="LOW_INFORMATION_OR_BUDGET", work_counts={}))
                continue
            if branch == "mixed":
                raw_checks = min(remaining["initial_checks"], remaining["full_checks"])
                cfg = dict(p3p_limit=remaining["systems"],
                           proposal_limit=remaining["proposals"],
                           raw_full_checks=raw_checks,
                           full_checks_limit=remaining["full_checks"],
                           refine_seeds=remaining["refine_starts"],
                           max_outer=2, max_nfev=8, final_limit=16)
                result = generate_mixed(sub, cfg)
                work = result["work_counts"]
                used = dict(systems=work["p3p_calls"], proposals=work["pose_proposals"],
                            initial_checks=min(raw_checks, work["full_checks"]),
                            full_checks=work["full_checks"], refine_starts=work["refine_seeds"])
            else:
                raw_checks = min(remaining["initial_checks"], remaining["full_checks"])
                cfg = dict(system_limit=remaining["systems"],
                           proposal_limit=remaining["proposals"],
                           outer_keep=min(5, max(1, math.ceil(raw_checks / 6))),
                           full_checks_limit=remaining["full_checks"],
                           refine_seeds=remaining["refine_starts"])
                result = generate_vertex_only(sub, cfg)
                work = result["work_counts"]
                used = dict(systems=work["d4_calls"], proposals=work["projections"],
                            initial_checks=min(raw_checks, work["full_checks"]),
                            full_checks=work["full_checks"], refine_starts=work["refine_seeds"])
            for name, value in used.items():
                remaining[name] -= value
                if remaining[name] < 0:
                    raise AssertionError(f"G0 budget exceeded: {name}")
            accepted = guard.filter(result["candidates"], "final")
            for candidate in accepted:
                candidate["_roi_index"] = index
                all_candidates.append(candidate)
            roi_runs.append(dict(roi_index=index, branch=branch,
                                 candidates=len(accepted), work_counts=work,
                                 elapsed_ms=result.get("timings", {}).get("total_ms")))
    K = np.asarray(record["K"], dtype=float)
    merged = []
    for candidate in sorted(all_candidates, key=candidate_rank):
        if not geometry_duplicate(candidate, merged, K):
            merged.append(candidate)
        if len(merged) >= limits["final_candidates"]:
            break
    for rank, candidate in enumerate(merged, 1):
        candidate["rank"] = rank
        candidate.pop("_roi_index", None)
    return dict(frame_key=record.get("frame_key"), candidates=merged,
                empty_slots=16-len(merged), candidate_limit=16,
                observed_point_count=total_points,
                status="EXPERIMENTAL" if merged else "NO_SUPPORTED_PROPOSAL",
                roi_runs=roi_runs, work_remaining=remaining,
                surface_guard=guard.report(),
                layer_report=dict(layers), visibility_report=dict(visibility),
                timings=dict(total_ms=1000 * (time.perf_counter() - started)))
