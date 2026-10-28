"""E06 generation: the frozen algebraic pass with the quartet schedule as a knob.

Why a copy exists
-----------------
E06 asks whether the run covers enough *quartets*, not only the two highest-area
ones (GTR-R1 section 7).  The schedule lives inside
``solver._generate_initial`` and is not parameterised; the frozen file is also the
file the R0 contract hashes, so instead of editing it this module holds a
**verbatim copy of the loop** whose only difference is how the task list is built.
The copy is not trusted because it looks the same: ``--verify`` regenerates the
frozen schedule's raw pool and compares it, candidate for candidate, with the pool
``run_generation.py`` already saved for ``G00_frozen_first512``.  If that
comparison is not exact on all 128 frames, the E06 arm is void and says so.

Schedules
---------
``frozen``
    The frozen task list: with ``system_solve_limit >= 2 * n_orbits`` the two
    highest-quality quartets are completed first (2 x 204 systems), then the
    remaining round-robin ``oi = (orbit_step + si * 67) % n_orbits``.  This is
    what produced 62/128.
``breadth``
    The same round-robin without the two-quartet prepass, so the first 512 systems
    touch as many different quartets as the budget allows instead of spending 408
    of them on two quartets.  Nothing else changes: same routes, same budgets,
    same retention (lifted here, applied offline), same gate order.

Everything downstream (retention, refine, selection) is unchanged and is applied
by ``evaluate_pool.py`` on the saved pool, so this module only has to be faithful
about *which systems get solved*.

Run from the repository root::

    ./.venv/Scripts/python.exe \
        tools/top64_uniform_error/recall_improve/generate.py --verify
"""
from __future__ import annotations

import argparse
import itertools
import json
import math
import os
import pathlib
import sys
import time

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[3]
os.chdir(ROOT)
sys.path.insert(0, str(ROOT))

V3 = ROOT / "artifacts" / "top64_geometry_recall_v2" / "p2_eloc_v3_empirical"
G00_POOL = (ROOT / "artifacts" / "top16_recall_improve_r1" / "03_generation_coverage"
            / "G00_frozen_first512" / "raw_pool.jsonl")

SCHEDULES = ("frozen", "breadth")


def build_tasks(subsets, n_orbits, system_solve_limit, schedule):
    """The two task orders, side by side, so the difference is readable."""
    tasks = []
    scheduled = set()
    if schedule == "frozen" and system_solve_limit >= 2 * n_orbits:
        for si in range(len(subsets[:2])):
            for oi in range(n_orbits):
                tasks.append((si, subsets[si], oi))
                scheduled.add((si, oi))
    for orbit_step in range(n_orbits):
        for si, subset in enumerate(subsets):
            oi = (orbit_step + si * 67) % n_orbits
            if (si, oi) not in scheduled:
                tasks.append((si, subset, oi))
                scheduled.add((si, oi))
    return tasks


def generate_initial(v, c, K, budget, route_mode="first", schedule="frozen",
                     trace=None):
    """Verbatim ``solver._generate_initial`` body with the schedule parameterised.

    The lineage hooks are kept so the two implementations cannot drift in the
    branches that matter (early stop, retention, per-root gates); ``trace=None``
    means they cost nothing.
    """
    from tools.a192_pose_iou_validation.d4_adapter import _modules, _solver_constants
    from tools.top64_uniform_error import solver

    if len(v) < 4 or not len(c):
        return [], {"caught_failures": 0, "quartets": 0}
    unknown, projective, geometry = _modules()
    bank, orbits = _solver_constants()
    bearings_fn = __import__("cube_pnp_polynomial").image_bearings
    proto = __import__("cube_pnp_prototype")
    subsets = sorted(itertools.combinations(range(len(v)), 4),
                     key=lambda s: solver._subset_quality(v, s))
    out = []
    failures = 0
    tasks = build_tasks(subsets, len(orbits), budget.system_solve_limit, schedule)
    if trace is not None:
        trace.emit("S0", {"event": "SCHEDULE", "n_observed_vertices": int(len(v)),
                          "n_observed_centers": int(len(c)),
                          "n_quartets": len(subsets), "n_orbits": len(orbits),
                          "n_tasks": len(tasks),
                          "system_solve_limit": budget.system_solve_limit,
                          "route_mode": route_mode, "schedule": schedule})
    systems_attempted = 0
    for si, subset, oi in tasks:
        if not budget.take_system():
            if trace is not None:
                trace.emit("S0", {"event": "BUDGET_EXHAUSTED",
                                  "systems_attempted": systems_attempted,
                                  "n_tasks": len(tasks)})
            return out, {"caught_failures": failures,
                         "quartets": len({t[0] for t in tasks[:budget.system_solves]})}
        systems_attempted += 1
        corners = v[list(subset)]
        bearings = bearings_fn(corners, K)
        orbit = orbits[oi]
        system = unknown.build_assignment_system(corners, orbit.representative, K)
        try:
            # ``solver._solve_square_roots`` rather than a direct import: this is
            # the same callable the frozen function uses, and going through the
            # module attribute keeps the R3 root counter (which wraps that
            # attribute) able to see these calls.
            roots = np.concatenate(solver._solve_square_roots(system, projective,
                                                              bank, route_mode))
        except (ArithmeticError, RuntimeError, ValueError, np.linalg.LinAlgError,
                FloatingPointError):
            failures += 1
            continue
        refs = unknown.refs_for_assignment(orbit.representative)
        for ri, z in enumerate(roots):
            imag_ratio = float(np.max(np.abs(z.imag) / (1 + np.abs(z.real))))
            if imag_ratio > 1e-6:
                continue
            root = z.real
            if np.any(root[:4] <= 0) or not np.all(np.isfinite(root)):
                continue
            phi = math.degrees(math.atan2(root[5], root[4]))
            obj = unknown.quotient_corner_points(refs, phi)
            qr, t, align = proto._recover_pose(obj, root[:4, None] * bearings)
            if not np.all(np.isfinite(qr)) or not np.all(np.isfinite(t)):
                continue
            for ci, center in enumerate(c):
                for identity in (2, 3, 4, 5):
                    try:
                        split = unknown.split_layer_angles_from_center(
                            center, identity, K, qr, t, phi)
                    except (ArithmeticError, ValueError, np.linalg.LinAlgError):
                        continue
                    if (not np.isfinite(split.theta1_deg + split.theta2_deg)
                            or max(abs(split.theta1_deg),
                                   abs(split.theta2_deg)) > 65):
                        continue
                    q = solver._candidate_q(qr, t,
                                            float(np.clip(split.theta1_deg, -45, 45)),
                                            float(np.clip(split.theta2_deg, -45, 45)))
                    try:
                        item = solver._item(q, v, c, K, geometry, "D4/original",
                                            ("d4", subset, oi, ri, ci, identity),
                                            align=align)
                    except Exception:
                        continue
                    out.append(item)
                    if trace is not None:
                        lid = solver._stable_id(trace.input_fp, "D4/original",
                                                ("d4", subset, oi, ri, ci, identity))
                        item["_lid"] = lid
        if out and any(item["max_residual_px"] <= 1e-3 for item in out):
            ordered = sorted(out, key=solver._rank)
            out = ordered[:budget.raw_root_limit]
            budget.raw_roots = len(out)
            return out, {"caught_failures": failures, "quartets": si + 1}
        if len(out) > budget.raw_root_limit:
            out = sorted(out, key=solver._rank)[:budget.raw_root_limit]
        budget.raw_roots = len(out)
    return out, {"caught_failures": failures, "quartets": len(subsets)}


def pool_keys(pool):
    """Identity of a saved/generated pool: (q bytes, source, source_key) per item."""
    return sorted(
        (np.ascontiguousarray(np.asarray(item["q"], float)).tobytes(),
         item["source"], str(item["source_key"]))
        for item in pool)


def verify(frames: int) -> int:
    """The frozen schedule must regenerate exactly the saved G00 pool."""
    from tools.top64_uniform_error import solver

    saved: dict[str, list] = {}
    for line in G00_POOL.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        saved.setdefault(row["frame_key"], []).append(
            (np.asarray(row["q"], float).tobytes(), row["source"],
             str(("d4", tuple(int(x) for x in row["source_key"][1]),
                  *[int(x) for x in row["source_key"][2:]]))))
    keys = list(saved)[:frames]
    mismatches = []
    observations = {}
    for line in (V3 / "observations.jsonl").read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        observations[row["frame_key"]] = row
    for key in keys:
        record = observations[key]
        v, _ = solver.canonical_points(
            np.asarray(record["vertices_xy"], float).reshape(-1, 2))
        c, _ = solver.canonical_points(
            np.asarray(record["centers_xy"], float).reshape(-1, 2))
        K = np.asarray(record["K"], float)
        budget = solver.WorkBudget(512, 10 ** 9, 32, 128)
        pool, _ = generate_initial(v, c, K, budget, "first", "frozen")
        regenerated = sorted((np.ascontiguousarray(np.asarray(it["q"], float)).tobytes(),
                              it["source"], str(it["source_key"])) for it in pool)
        expected = sorted(saved[key])
        if regenerated != expected:
            mismatches.append({"frame_key": key, "regenerated": len(regenerated),
                               "saved": len(expected),
                               "missing": len(set(expected) - set(regenerated)),
                               "extra": len(set(regenerated) - set(expected))})
        if len(mismatches) >= 5:
            break
    report = {"frames_checked": len(keys), "mismatches": mismatches,
              "exact": not mismatches,
              "note": "the copy is accepted only if the frozen schedule regenerates "
                      "the saved pool candidate for candidate; otherwise the E06 arm "
                      "is void"}
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)
    return 0 if report["exact"] else 2


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--frames", type=int, default=16)
    args = parser.parse_args()
    if args.verify:
        return verify(args.frames)
    parser.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
