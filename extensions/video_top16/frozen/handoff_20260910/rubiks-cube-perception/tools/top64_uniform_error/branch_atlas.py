"""Experiment 1: full-root noise branch atlas for the D4 algebraic solver.

The colleague's framework names five ways a real root can be lost under noise:
  (1) ill-conditioned elimination template,
  (2) too-strict root filter,
  (3) the 7th (redundant) equation deleting a no-longer-exactly-consistent root,
  (4) the root drifting near a singularity  (sigma_min(J) -> 0, branch collision),
  (5) branch mismatch across noise levels.

This diagnostic isolates the *algebraic* core: a single clean, correct
cross-layer assignment is held FIXED, a fixed noise direction ("noise ray") is
scaled by eps, and at each eps the 32 complex roots of the square system are
tracked.  It records -- per root and for the tracked true root in particular --
the first filter that would reject it, sigma_min of the polynomial Jacobian,
and the 7th-equation residual, so we can see *where* the pipeline drops the
true pose as image noise grows.

This script does NOT feed the anonymous 204-orbit enumeration or any GT-guided
scoring; it is a solver-internal diagnostic.  GT is used only to seed the clean
observation and to label the true root at eps=0.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import cv2
import numpy as np

from tools.a192_pose_iou_validation.d4_adapter import _modules, _solver_constants

REPO = Path(__file__).resolve().parents[2]
OUT_ROOT = REPO / "artifacts" / "top64_uniform_error_v1" / "development" / "branch_atlas"

# A fixed, valid cross-layer assignment: upper corners 0,1 and lower corners 4,7.
# The upper edge (0-1) runs along +y, the lower edge (4-7) is a diagonal, so the
# four corners are not coplanar and the configuration is generic.
ASSIGNMENT = (0, 1, 4, 7)

# Off-axis equatorial center used downstream for the layer-angle split.
CENTER_INDEX = 4

# eps = per-keypoint image displacement (px), applied along a fixed unit
# direction per point.  Fine spacing near 0 lets nearest-in-variable-space
# continuation track the true branch without a homotopy predictor.
EPS_SWEEP = (0.0, 0.05, 0.1, 0.2, 0.35, 0.5, 0.75, 1.0, 1.5, 2.0,
             3.0, 4.0, 5.0, 7.0, 10.0)

NEAR_REAL = 1e-6
SEVENTH_EQ_TOL = 1e-7
ANGLE_BOUND_DEG = 65.0


def _project(points, rvec, tvec, K):
    pts, _ = cv2.projectPoints(np.asarray(points, float).reshape(-1, 3), rvec, tvec, K, None)
    return pts.reshape(-1, 2)


def _rot_err_deg(R_est, R_gt):
    rel = R_est @ R_gt.T
    cosang = (np.trace(rel) - 1.0) / 2.0
    return float(math.degrees(math.acos(float(np.clip(cosang, -1.0, 1.0)))))


def var_distance(a, b):
    """Scale-invariant distance in [lambda0..3, c, s] variable space."""
    da = np.asarray(a[:4], float) - np.asarray(b[:4], float)
    scale = 1.0 + float(np.linalg.norm(b[:4]))
    dangle = np.asarray(a[4:], float) - np.asarray(b[4:], float)
    return float(np.sqrt(np.sum((da / scale) ** 2) + np.sum(dangle ** 2)))


def cvar_distance(a, b):
    """Complex-aware scale-invariant distance (roots can collide in C-space)."""
    da = np.asarray(a[:4]) - np.asarray(b[:4])
    scale = 1.0 + float(np.linalg.norm(np.asarray(b[:4], float)))
    dangle = np.asarray(a[4:]) - np.asarray(b[4:])
    return float(np.sqrt(np.sum(np.abs(da / scale) ** 2) + np.sum(np.abs(dangle) ** 2)))


def build_clean(params):
    """Construct the clean observation and the exact true root for one config."""
    K = np.asarray(params["K"], float).reshape(3, 3)
    rvec_gt = np.asarray(params["rvec_gt"], float).reshape(3, 1)
    tvec_gt = np.asarray(params["tvec_gt"], float).reshape(3, 1)
    theta1 = float(params["theta1_deg"])
    theta2 = float(params["theta2_deg"])
    phi_deg = theta1 + theta2

    unknown, _projective, _geometry = _modules()
    poly = __import__("cube_2x2_polynomial")
    proto = __import__("cube_pnp_prototype")

    refs = [proto.CubePointRef("corner", i) for i in ASSIGNMENT]
    quotient_rvec = poly.quotient_pose(rvec_gt, theta1)
    object_points = poly.quotient_corner_points(refs, phi_deg)
    R_bar, _ = cv2.Rodrigues(quotient_rvec)
    camera = object_points @ R_bar.T + tvec_gt.reshape(1, 3)
    # The points are already in camera coordinates; de-homogenize through K.
    clean_2d = (K @ camera.T).T
    clean_2d = clean_2d[:, :2] / clean_2d[:, 2:3]

    true_root = poly.ground_truth_variables(clean_2d, refs, K, quotient_rvec, tvec_gt, phi_deg)
    # Clean off-axis center in the FULL pose (equatorial centers do not rotate).
    center_3d = __import__("cube_geometry").CENTERS_3D[CENTER_INDEX]
    center_clean = _project(center_3d, rvec_gt, tvec_gt, K)[0]

    return {
        "K": K, "refs": refs, "quotient_rvec_gt": quotient_rvec, "tvec_gt": tvec_gt,
        "rvec_gt": rvec_gt, "phi_deg": phi_deg, "theta1": theta1, "theta2": theta2,
        "clean_2d": clean_2d, "true_root": true_root, "center_clean": center_clean,
        "R_bar_gt": R_bar,
    }


def solve_and_metrics(clean, noisy_2d, eps):
    """Solve the 32 roots of the full 7-equation system and compute per-root metrics."""
    poly = __import__("cube_2x2_polynomial")
    _unknown, projective, _geometry = _modules()
    bank = _solver_constants()[0]
    system = poly.build_corner_quotient_system(noisy_2d, clean["refs"], clean["K"])

    # Sigma_min of the full 7x6 Jacobian is evaluated at each root later; solve first.
    solved, diag = projective.solve_projective_template_full(system, bank=bank, native=True)
    roots = np.asarray(solved.roots)  # (32, 6) complex
    n = len(roots)
    rel_imag = np.max(np.abs(roots.imag) / (1.0 + np.abs(roots.real)), axis=1)
    finite = np.all(np.isfinite(roots.real), axis=1)
    min_depth = np.where(finite, np.min(roots.real[:, :4], axis=1), -np.inf)
    pos_depth = finite & (min_depth > 0.0)
    resid7 = np.full(n, np.nan)
    sigma_min = np.full(n, np.nan)
    for i in range(n):
        z = roots[i].real
        resid7[i] = float(np.max(np.abs(system.evaluate(z))))
        J = system.jacobian(z)
        sv = np.linalg.svd(J, compute_uv=False)
        sigma_min[i] = float(sv[-1])
    return system, roots, rel_imag, pos_depth, min_depth, resid7, sigma_min, diag


def track(clean, direction, eps_sweep, seed):
    """Track the true root across the eps sweep via nearest-variable continuation."""
    unknown, projective, _geometry = _modules()
    proto = __import__("cube_pnp_prototype")
    bearings_fn = __import__("cube_pnp_polynomial").image_bearings
    poly = __import__("cube_2x2_polynomial")

    rows = []
    current = None  # true-root position at previous eps (variable space)
    for eps in eps_sweep:
        noisy_2d = clean["clean_2d"] + eps * direction
        try:
            system, roots, rel_imag, pos_depth, min_depth, resid7, sigma_min, diag = \
                solve_and_metrics(clean, noisy_2d, eps)
        except Exception as error:  # noqa: BLE001
            rows.append({"eps": eps, "solve_error": f"{type(error).__name__}: {error}"})
            continue

        # Locate the true root: at eps=0 use proximity to the exact GT root,
        # otherwise continue from the previous position.
        if current is None:
            dist = np.array([var_distance(roots[i].real, clean["true_root"]) for i in range(len(roots))])
            true_idx = int(np.argmin(dist))
        else:
            dist = np.array([var_distance(roots[i].real, current) for i in range(len(roots))])
            true_idx = int(np.argmin(dist))
        current = roots[true_idx].real.copy()

        # Branch-collision indicators (independent of the filter chain):
        #   nn_sep          distance to the nearest *other* root in C-space,
        #   dist_to_gt_root distance from the tracked root to the GT-pose root
        #                   re-projected onto the noisy bearings.
        nn_sep = float(min(cvar_distance(roots[true_idx], roots[j])
                           for j in range(len(roots)) if j != true_idx))
        gt_root = poly.ground_truth_variables(
            noisy_2d, clean["refs"], clean["K"], clean["quotient_rvec_gt"],
            clean["tvec_gt"], clean["phi_deg"])
        dist_to_gt = var_distance(roots[true_idx].real, gt_root)

        z = roots[true_idx]
        root = z.real
        phi = math.degrees(math.atan2(root[5], root[4]))
        obj = unknown.quotient_corner_points(clean["refs"], phi)
        bearings = bearings_fn(noisy_2d, clean["K"])
        qr, t, align = proto._recover_pose(obj, root[:4, None] * bearings)
        R_est, _ = cv2.Rodrigues(qr)
        rot_err = _rot_err_deg(R_est, clean["R_bar_gt"])
        trans_err = float(np.linalg.norm(t.reshape(-1) - clean["tvec_gt"].reshape(-1)))
        phi_err = abs(phi - clean["phi_deg"])

        # Layer-angle split from the clean off-axis center.
        split_err = {}
        try:
            split = unknown.split_layer_angles_from_center(
                clean["center_clean"], CENTER_INDEX, clean["K"], qr, t, phi)
            split_err = {
                "theta1_deg": float(split.theta1_deg),
                "theta2_deg": float(split.theta2_deg),
                "theta1_err": abs(split.theta1_deg - clean["theta1"]),
                "theta2_err": abs(split.theta2_deg - clean["theta2"]),
                "split_sigma_min": float(split.sigma_min),
                "circle_residual": float(split.circle_residual),
                "linear_residual": float(split.linear_residual),
            }
        except Exception:  # noqa: BLE001
            split_err = {"split_error": True}

        # First-loss stage under the two filter chains.
        stage_current = None
        if not (rel_imag[true_idx] < NEAR_REAL):
            stage_current = "near_real"
        elif not pos_depth[true_idx]:
            stage_current = "positive_depth"
        elif not np.all(np.isfinite(root)):
            stage_current = "finite"
        elif not (np.all(np.isfinite(qr)) and np.all(np.isfinite(t))):
            stage_current = "recover_pose"
        elif not split_err.get("split_error") and (
                not math.isfinite(split_err["theta1_deg"] + split_err["theta2_deg"])
                or max(abs(split_err["theta1_deg"]), abs(split_err["theta2_deg"])) > ANGLE_BOUND_DEG):
            stage_current = "angle_bound"
        stage_legacy = None
        if not (rel_imag[true_idx] < NEAR_REAL):
            stage_legacy = "near_real"
        elif not pos_depth[true_idx]:
            stage_legacy = "positive_depth"
        elif resid7[true_idx] > SEVENTH_EQ_TOL:
            stage_legacy = "seventh_equation"

        census = {
            "n_roots": int(len(roots)),
            "near_real": int(np.sum(rel_imag < NEAR_REAL)),
            "positive_depth": int(np.sum(pos_depth)),
            "pass_seventh": int(np.sum(pos_depth & (resid7 <= SEVENTH_EQ_TOL))),
        }
        rows.append({
            "eps": eps,
            "true_root_index": true_idx,
            "tracked_dist_to_prev": float(dist[true_idx]),
            "rel_imag": float(rel_imag[true_idx]),
            "min_depth": float(min_depth[true_idx]),
            "resid7": float(resid7[true_idx]),
            "sigma_min_J": float(sigma_min[true_idx]),
            "nn_sep": nn_sep,
            "dist_to_gt_root": dist_to_gt,
            "phi_err_deg": phi_err,
            "rot_err_deg": rot_err,
            "trans_err": trans_err,
            "alignment_rms": float(align),
            "first_loss_current": stage_current,
            "first_loss_legacy": stage_legacy,
            "census": census,
            "split": split_err,
            "omitted_equation": _str_omitted(diag),
        })
    return rows


def _str_omitted(diag):
    try:
        return str(getattr(diag, "omitted_equation", None))
    except Exception:  # noqa: BLE001
        return "?"


def fixed_directions(n_dirs, seed):
    rng = np.random.default_rng(seed)
    directions = []
    for _ in range(n_dirs):
        u = rng.normal(size=(4, 2))
        u /= np.linalg.norm(u, axis=1, keepdims=True)
        directions.append(u)
    return directions


CONFIGS = {
    "static_c0": {
        "K": [[390.0, 0.0, 640.0], [0.0, 390.0, 360.0], [0.0, 0.0, 1.0]],
        "rvec_gt": [-0.1877000441919374, 1.0389723781113362, 0.898097196182212],
        "tvec_gt": [0.22092145709188238, -1.0135674756836326, 9.321396382402334],
        "theta1_deg": 0.0, "theta2_deg": 0.0,
    },
    "double_s8": {
        "K": [[390.0, 0.0, 640.0], [0.0, 390.0, 360.0], [0.0, 0.0, 1.0]],
        "rvec_gt": [-0.1479090478090484, -0.7069514721629432, 1.2009610035635117],
        "tvec_gt": [-1.2803344195582942, 0.2149288250776831, 12.116645826411794],
        "theta1_deg": 19.50346687894149, "theta2_deg": 42.890305517862316,
    },
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", choices=sorted(CONFIGS), default="double_s8")
    ap.add_argument("--n-dirs", type=int, default=3)
    ap.add_argument("--seed", type=int, default=20260914)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    clean = build_clean(CONFIGS[args.config])
    print(f"config={args.config}  assignment={ASSIGNMENT}  center_index={CENTER_INDEX}")
    print(f"phi_gt={clean['phi_deg']:.3f} deg   theta1={clean['theta1']:.3f}  theta2={clean['theta2']:.3f}")
    print(f"clean_2d =\n{np.array2string(clean['clean_2d'], precision=3)}")
    print(f"true_root(eps=0) = {np.array2string(clean['true_root'], precision=6)}")

    out_dir = args.out or (OUT_ROOT / args.config)
    out_dir.mkdir(parents=True, exist_ok=True)

    all_rows = {}
    for d in range(args.n_dirs):
        direction = fixed_directions(1, seed=args.seed + 1000 * d)[0]
        rows = track(clean, direction, EPS_SWEEP, seed=args.seed + 1000 * d)
        all_rows[f"dir{d}"] = rows

        print(f"\n=== direction {d} ===")
        print(f"{'eps':>6} {'idx':>3} {'imag':>8} {'resid7':>9} {'sig_min':>9} {'nn_sep':>8} "
              f"{'d2gt':>8} {'phiErr':>7} {'rotErr':>7} {'loss_cur':>14} {'loss_leg':>12}")
        for r in rows:
            if "solve_error" in r:
                print(f"{r['eps']:6.2f}  SOLVE ERROR: {r['solve_error']}")
                continue
            loss_cur = r["first_loss_current"] or "-"
            loss_leg = r["first_loss_legacy"] or "-"
            print(f"{r['eps']:6.2f} {r['true_root_index']:3d} {r['rel_imag']:8.2e} "
                  f"{r['resid7']:9.2e} {r['sigma_min_J']:9.2e} {r['nn_sep']:8.2e} "
                  f"{r['dist_to_gt_root']:8.2e} {r['phi_err_deg']:7.3f} {r['rot_err_deg']:7.3f} "
                  f"{loss_cur:>14} {loss_leg:>12}")

    # Serialize (arrays already scalar in rows).
    payload = {
        "config": args.config, "config_params": CONFIGS[args.config],
        "assignment": list(ASSIGNMENT), "center_index": CENTER_INDEX,
        "eps_sweep": list(EPS_SWEEP), "seed": args.seed,
        "clean": {
            "clean_2d": clean["clean_2d"].tolist(),
            "true_root": clean["true_root"].tolist(),
            "center_clean": clean["center_clean"].tolist(),
            "phi_deg": clean["phi_deg"],
        },
        "directions": all_rows,
    }
    out_json = out_dir / "atlas.json"
    out_json.write_text(json.dumps(payload, indent=1, allow_nan=True), encoding="utf-8")
    print(f"\nwrote {out_json}")


if __name__ == "__main__":
    sys.exit(main())
