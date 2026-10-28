"""Adapter from anonymous point observations to the standalone D4 solver.

This experimental adapter deliberately ignores ``source_id``.  Four-corner
subsets and one-center hypotheses are solved by the supplied complete D4
correspondence enumeration, then ranked with every observed point.
"""
from __future__ import annotations

from dataclasses import asdict
from functools import lru_cache
import importlib
import itertools
import os
from pathlib import Path
import sys
import time

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment


_REPO = Path(__file__).resolve().parents[2]
_D4_ROOT = (_REPO.parents[1] / "external_review" / "d4_20260913" /
            "GodsEye_unknown_correspondence_D4_20260913")
# 测试时允许指定同源码编译的本机内核，默认 Windows 路径保持兼容。
_NATIVE_LIBRARY = Path(os.environ.get(
    "GODSEYE_CUBE_POLISH_LIBRARY",
    str(_REPO / "test" / "positionSolve" / "native" / "cube_polish.dll"),
))


@lru_cache(maxsize=1)
def _modules():
    if not (_D4_ROOT / "pipeline.py").is_file():
        raise FileNotFoundError(f"D4 package is missing: {_D4_ROOT}")
    # The supplied package uses intentionally standalone, top-level imports.
    # Insert it before importing any of those unique module names.
    root = str(_D4_ROOT)
    if root not in sys.path:
        sys.path.insert(0, root)
    unknown = importlib.import_module("cube_2x2_unknown_correspondence")
    projective = importlib.import_module("cube_2x2_projective_template")
    geometry = importlib.import_module("cube_geometry")
    native = importlib.import_module("native.cube_polish")
    # The standalone bridge binds its default path when the function is
    # defined. Preload the byte-identical, already validated repository DLL,
    # then make subsequent no-argument calls return that exact handle.
    native.load_kernel.cache_clear()
    loaded_kernel = native.load_kernel(_NATIVE_LIBRARY)
    native.load_kernel = lambda path=None: loaded_kernel
    return unknown, projective, geometry


@lru_cache(maxsize=1)
def _solver_constants():
    unknown, projective, _ = _modules()
    return projective.ProjectiveTemplateBank(), unknown.assignment_orbits()


def _solve_quartet(corners, center, K):
    unknown, projective, _ = _modules()
    bank, orbits = _solver_constants()
    quotient = []
    calls = roots = full_roots = 0
    for orbit in orbits:
        system = unknown.build_assignment_system(corners, orbit.representative, K)
        solved, _ = projective.solve_projective_template_full(
            system, bank=bank, native=True)
        feasible = unknown.redundant_equation_roots(system, solved.roots)
        calls += 1
        roots += len(solved.roots)
        full_roots += len(feasible)
        for assignment in orbit.members:
            quotient.extend(unknown.recover_quotient_candidates(
                corners, assignment, K, feasible))
    full = unknown.split_unknown_center_candidates(quotient, center, K)
    return full, {"algebraic_solves": calls,
                  "square_roots": roots,
                  "representative_full_seven_roots": full_roots,
                  "quotient_candidates": len(quotient)}


def _project_candidate(candidate, K):
    _, _, geometry = _modules()
    corners = geometry.get_dynamic_corners(
        "z", candidate.theta1_deg, candidate.theta2_deg)
    corner_xy, _ = cv2.projectPoints(corners, candidate.rvec, candidate.tvec, K, None)
    center_xy, _ = cv2.projectPoints(
        geometry.CENTERS_3D, candidate.rvec, candidate.tvec, K, None)
    return corner_xy.reshape(-1, 2), center_xy.reshape(-1, 2)


def _anonymous_match(observed, predicted, miss_cost_px=25.0):
    observed = np.asarray(observed, dtype=np.float64).reshape(-1, 2)
    predicted = np.asarray(predicted, dtype=np.float64).reshape(-1, 2)
    if not len(observed):
        return 0.0, []
    distances = np.linalg.norm(observed[:, None] - predicted[None, :], axis=2)
    # Dummy columns make false positives explicit without forcing them onto a
    # model point. Clean validation never needs the dummy branch.
    cost = np.concatenate((distances,
                           np.full((len(observed), len(observed)), miss_cost_px)), axis=1)
    rr, cc = linear_sum_assignment(cost)
    values = [float(cost[r, c]) for r, c in zip(rr, cc)]
    return float(np.sqrt(np.mean(np.square(values)))), [
        int(c) if c < len(predicted) else None for c in cc]


def _geometry_distance(left, right):
    distances = np.linalg.norm(left[:, None] - right[None, :], axis=2)
    rr, cc = linear_sum_assignment(distances)
    return float(np.max(distances[rr, cc]))


def _retain_geometry_distinct(candidates, limit=5, tolerance_px=1e-3):
    kept = []
    for item in sorted(candidates, key=lambda x: (x["observation_rms_px"],
                                                   x["subset"], x["center_observation"])):
        if any(_geometry_distance(item["projected_corners"], old["projected_corners"])
               <= tolerance_px and
               _geometry_distance(item["projected_centers"], old["projected_centers"])
               <= tolerance_px for old in kept):
            continue
        kept.append(item)
        if len(kept) == limit:
            break
    return kept


def solve_d4_top5(observation, K, *, clean_early_stop_px=1e-3):
    """Return up to five anonymous, geometry-distinct D4 pose candidates."""
    started = time.perf_counter()
    vertices = np.asarray([p.xy for p in observation.vertices], dtype=np.float64).reshape(-1, 2)
    centers = np.asarray([p.xy for p in observation.centers], dtype=np.float64).reshape(-1, 2)
    if len(vertices) < 4 or not len(centers):
        return [], {"reason": "INSUFFICIENT_POINTS", "vertex_count": len(vertices),
                    "center_count": len(centers), "elapsed_ms": 0.0,
                    "subset_attempts": 0, "algebraic_solves": 0}
    raw = []
    attempts = calls = failures = 0
    stopped_on_exact_fit = False
    for subset in itertools.combinations(range(len(vertices)), 4):
        corner_input = vertices[list(subset)]
        for center_index, center in enumerate(centers):
            attempts += 1
            try:
                solved, diag = _solve_quartet(corner_input, center, K)
                calls += diag["algebraic_solves"]
            except (ArithmeticError, ValueError, RuntimeError, np.linalg.LinAlgError):
                failures += 1
                continue
            for candidate in solved:
                projected_corners, projected_centers = _project_candidate(candidate, K)
                vrms, _ = _anonymous_match(vertices, projected_corners)
                crms, _ = _anonymous_match(centers, projected_centers)
                total = float(np.sqrt((len(vertices)*vrms*vrms + len(centers)*crms*crms) /
                                      (len(vertices)+len(centers))))
                raw.append({"candidate": candidate, "observation_rms_px": total,
                            "vertex_rms_px": vrms, "center_rms_px": crms,
                            "subset": tuple(int(i) for i in subset),
                            "center_observation": int(center_index),
                            "projected_corners": projected_corners,
                            "projected_centers": projected_centers})
            if raw and min(x["observation_rms_px"] for x in raw) <= clean_early_stop_px:
                stopped_on_exact_fit = True
                break
        if stopped_on_exact_fit:
            break
    selected = _retain_geometry_distinct(raw, limit=5)
    outputs = []
    for rank, item in enumerate(selected, 1):
        candidate = item["candidate"]
        outputs.append({"rank": rank,
            "observation_cost": item["observation_rms_px"],
            "refined": False,
            "output": {"rvec": np.asarray(candidate.rvec).tolist(),
                       "tvec": np.asarray(candidate.tvec).tolist(),
                       "axis": "z",
                       "theta1_deg": float(candidate.theta1_deg),
                       "theta2_deg": float(candidate.theta2_deg)},
            "source": {"corner_subset": list(item["subset"]),
                       "center_observation": item["center_observation"],
                       "assignment": list(candidate.assignment),
                       "center_identity": int(candidate.center_index)},
            "vertex_rms_px": item["vertex_rms_px"],
            "center_rms_px": item["center_rms_px"]})
    return outputs, {"reason": "OK" if outputs else "NO_CANDIDATES",
        "vertex_count": len(vertices), "center_count": len(centers),
        "subset_attempts": attempts, "algebraic_solves": calls,
        "caught_failures": failures, "raw_full_pose_candidates": len(raw),
        "candidate_count": len(outputs), "stopped_on_exact_fit": stopped_on_exact_fit,
        "elapsed_ms": 1000.0*(time.perf_counter()-started),
        "source_package": str(_D4_ROOT), "native_library": str(_NATIVE_LIBRARY)}
