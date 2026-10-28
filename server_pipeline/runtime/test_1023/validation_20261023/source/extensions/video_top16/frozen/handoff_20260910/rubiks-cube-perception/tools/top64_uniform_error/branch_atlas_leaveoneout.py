"""Experiment 2: PoseLib-style anti-noise wrapper (leave-one-out + soft ranking).

Experiment 1 showed the true root is lost only by *branch collision*: the
primary square system's true root merges with a spurious root and complexifies,
so the ``near_real`` filter drops it.  The colleague's anti-noise recipe is to
stop treating the 7th (redundant) equation as a hard 1e-7 gate and instead:

  * solve every leave-one-out template (each omits a different distance pair),
  * rank the pooled real, positive-depth roots by their *full* 7-equation
    residual (soft, noise-consistent), and
  * take the root(s) the templates agree on.

This script measures whether that wrapper recovers the true root at the eps
values where the single-template ``first`` route loses it.  New file only; no
production source is touched.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import cv2
import numpy as np

from tools.a192_pose_iou_validation.d4_adapter import _modules, _solver_constants
from tools.a192_pose_iou_validation.robust_d4_adapter import _solve_square_roots

from .branch_atlas import (
    ASSIGNMENT, CENTER_INDEX, CONFIGS, EPS_SWEEP,
    _rot_err_deg, build_clean, fixed_directions, var_distance,
)

REPO = Path(__file__).resolve().parents[2]
OUT_ROOT = REPO / "artifacts" / "top64_uniform_error_v1" / "development" / "branch_atlas"

NEAR_REAL = 1e-6


def _pose_error(clean, root, noisy_2d, unknown, proto, bearings_fn):
    """Recover quotient pose from a real root and compare to GT."""
    phi = math.degrees(math.atan2(root[5], root[4]))
    obj = unknown.quotient_corner_points(clean["refs"], phi)
    bearings = bearings_fn(noisy_2d, clean["K"])
    qr, t, _align = proto._recover_pose(obj, root[:4, None] * bearings)
    R_est, _ = cv2.Rodrigues(qr)
    rot_err = _rot_err_deg(R_est, clean["R_bar_gt"])
    trans_err = float(np.linalg.norm(t.reshape(-1) - clean["tvec_gt"].reshape(-1)))
    return {"phi_deg": phi, "phi_err": abs(phi - clean["phi_deg"]),
            "rot_err": rot_err, "trans_err": trans_err}


def _rank_summary(entries, clean, noisy_2d, unknown, proto, bearings_fn):
    """Rank of the true (min-rotation-error) root under residual sorting.

    ``entries`` is a list of ``(residual, root)`` for the real, positive-depth
    roots of one route.  The pipeline does not need the true root to be the
    residual *winner*; it only needs it to survive within the top-N candidates
    that downstream keypoint matching will consider.  So the decisive number
    here is ``best_rank_by_resid``: how many spurious roots the soft residual
    metric wrongly prefers over the true pose.  A rank of 1 means residual
    ranking already places the true root first; a rank <= a handful means a
    top-N pool easily contains it.
    """
    if not entries:
        return {}
    scored = []
    for resid, z in entries:
        err = _pose_error(clean, z.real, noisy_2d, unknown, proto, bearings_fn)
        scored.append((resid, err["rot_err"], err))
    order = sorted(range(len(scored)), key=lambda i: scored[i][0])  # ascending residual
    best_i = min(range(len(scored)), key=lambda i: scored[i][1])    # min rotation error
    rank = 1 + order.index(best_i)
    return {
        "n": len(scored),
        "best_rot_err": scored[best_i][1],
        "best_rank_by_resid": rank,
        "top1_resid": scored[order[0]][0],
        "top1_rot_err": scored[order[0]][1],
    }


def run(clean, direction, eps_sweep, seed):
    unknown, projective, _geometry = _modules()
    proto = __import__("cube_pnp_prototype")
    bearings_fn = __import__("cube_pnp_polynomial").image_bearings
    poly = __import__("cube_2x2_polynomial")
    bank = _solver_constants()[0]

    rows = []
    for eps in eps_sweep:
        noisy_2d = clean["clean_2d"] + eps * direction
        system = poly.build_corner_quotient_system(noisy_2d, clean["refs"], clean["K"])
        gt_root = poly.ground_truth_variables(
            noisy_2d, clean["refs"], clean["K"], clean["quotient_rvec_gt"],
            clean["tvec_gt"], clean["phi_deg"])

        # (a) single-template "first" route.
        first_ok = True
        first_err = {}
        first_rank = {}
        try:
            solved, _diag = projective.solve_projective_template_full(system, bank=bank, native=True)
            f_roots = np.asarray(solved.roots)
            rel = np.max(np.abs(f_roots.imag) / (1 + np.abs(f_roots.real)), axis=1)
            pos = np.min(f_roots.real[:, :4], axis=1) > 0.0
            idx = int(np.argmin([var_distance(f_roots[i].real, gt_root) for i in range(len(f_roots))]))
            first_ok = bool(rel[idx] < NEAR_REAL and pos[idx])
            first_err = _pose_error(clean, f_roots[idx].real, noisy_2d, unknown, proto, bearings_fn)
            first_entries = [
                (float(np.max(np.abs(system.evaluate(f_roots[i].real)))), f_roots[i])
                for i in np.flatnonzero((rel < NEAR_REAL) & pos)]
            first_rank = _rank_summary(first_entries, clean, noisy_2d, unknown, proto, bearings_fn)
        except Exception as error:  # noqa: BLE001
            first_ok = False
            first_err = {"error": f"{type(error).__name__}: {error}"}

        # (b) leave-one-out route: pool roots from every omitted-pair template.
        loo = {"recovered": False, "n_templates": 0, "n_real_pos": 0,
               "top1_resid7": None, "consensus": 0}
        try:
            groups = _solve_square_roots(system, projective, bank, "unique_omitted")
        except Exception as error:  # noqa: BLE001
            groups = []
            loo["error"] = f"{type(error).__name__}: {error}"
        loo["n_templates"] = len(groups)
        pooled = []
        for g in groups:
            gr = np.asarray(g)
            rel = np.max(np.abs(gr.imag) / (1 + np.abs(gr.real)), axis=1)
            pos = np.min(gr.real[:, :4], axis=1) > 0.0
            keep = np.flatnonzero((rel < NEAR_REAL) & pos)
            for i in keep:
                z = gr[i].real
                pooled.append((float(np.max(np.abs(system.evaluate(z)))), z))
        loo["n_real_pos"] = len(pooled)
        if pooled:
            pooled.sort(key=lambda p: p[0])
            top_resid, top_root = pooled[0]
            loo["top1_resid7"] = top_resid
            loo["top1_err"] = _pose_error(clean, top_root, noisy_2d, unknown, proto, bearings_fn)
            # Consensus: how many pooled roots sit within delta of the top root
            # (the same physical solution surfacing in several templates).
            delta = 0.05
            loo["consensus"] = int(sum(
                1 for _r, z in pooled if var_distance(z, top_root) <= delta))
            loo["recovered"] = bool(loo["top1_err"]["rot_err"] < 2.0)
            # Rank of the true (min-rotation-error) root under residual sorting.
            loo["rank"] = _rank_summary(pooled, clean, noisy_2d, unknown, proto, bearings_fn)

        rows.append({"eps": eps, "first_ok": first_ok, "first_err": first_err,
                     "first_rank": first_rank, "loo": loo})
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", choices=sorted(CONFIGS), default="double_s8")
    ap.add_argument("--n-dirs", type=int, default=3)
    ap.add_argument("--seed", type=int, default=20260914)
    args = ap.parse_args()

    clean = build_clean(CONFIGS[args.config])
    out_dir = OUT_ROOT / args.config
    out_dir.mkdir(parents=True, exist_ok=True)

    all_rows = {}
    for d in range(args.n_dirs):
        direction = fixed_directions(1, seed=args.seed + 1000 * d)[0]
        rows = run(clean, direction, EPS_SWEEP, seed=args.seed + 1000 * d)
        all_rows[f"dir{d}"] = rows

        print(f"\n=== {args.config} direction {d} ===")
        print(f"{'eps':>6} {'first_ok':>8} {'first_rk':>8} {'first_n':>7} {'loo_rk':>6} "
              f"{'loo_n':>5} {'loo_best':>8} {'top1_rot':>8} {'consensus':>9}")
        for r in rows:
            loo = r["loo"]
            first_txt = "OK" if r["first_ok"] else "LOST"
            fr = r.get("first_rank") or {}
            lr = loo.get("rank") or {}
            te = loo.get("top1_err") or {}
            top1_rot = te.get("rot_err")
            first_rk = fr.get("best_rank_by_resid")
            loo_rk = lr.get("best_rank_by_resid")
            print(f"{r['eps']:6.2f} {first_txt:>8} {_rk(first_rk):>8} {fr.get('n', 0):7d} "
                  f"{_rk(loo_rk):>6} {lr.get('n', 0):5d} {_fmt(lr.get('best_rot_err')):>8} "
                  f"{_fmt(top1_rot):>8} {loo.get('consensus', 0):9d}")

    out_json = out_dir / "atlas_leaveoneout.json"
    out_json.write_text(json.dumps({"config": args.config, "seed": args.seed,
                                    "directions": all_rows}, indent=1, allow_nan=True),
                        encoding="utf-8")
    print(f"\nwrote {out_json}")


def _fmt(x):
    if x is None:
        return "-"
    return f"{x:.3e}" if isinstance(x, float) and (abs(x) < 0.01 or abs(x) >= 1000) else f"{x:.3f}"


def _rk(x):
    return "-" if x is None else str(x)


if __name__ == "__main__":
    main()
