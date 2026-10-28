"""Per-frame diagnosis: is the true pose present in the *raw* algebraic pool?

Retired from the root-cause entry point by the GTR-v1 plan section 2.1: it reads
the budget-pruned initial pool, not every raw algebraic root.  Kept for historical
replay only; the replacement is the per-stage lineage trace.

For each "true-miss" frame (max facelet IoU < 0.65 over the emitted candidates,
16 per frame since the 2026-09-17 contract), this reruns the D4 generation step
and measures, for every raw root, the geometric distance between the root's
projected corners/centers and the GT projection.  A root whose projection sits
within ~a few px of GT is the correct pose having been *generated*; the question
is then whether refinement / selection dropped it, or whether it was never
generated at all.

Cheap geometric ranking runs over the whole ~512-root pool; the color-aware
native IoU is then computed only for the few nearest roots.

No production source is modified; output goes only to the given path.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from tools.a192_pose_iou_validation.robust_d4_refine import refine_state

from .generator_adapter import scene_from_gt
from .native_iou import prepare_native_gt, score_native
from .solver import WorkBudget, _generate_initial, _modules, _rank


def _greedy_match(A, B):
    """Mean nearest-neighbour distance from A to B (each B used once)."""
    A = np.asarray(A, float).reshape(-1, 2)
    B = np.asarray(B, float).reshape(-1, 2)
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


def _geo_err(item, gt_corners, gt_centers):
    return _greedy_match(item["projected_vertices"], gt_corners), \
        _greedy_match(item["projected_centers"], gt_centers)


def _to_candidate(q):
    return {
        "rvec": q[:3].tolist(),
        "tvec": q[3:6].tolist(),
        "axis": "z",
        "theta1_deg": float(np.degrees(q[6])),
        "theta2_deg": float(np.degrees(q[7])),
    }


def _iou_of(scene, native, q):
    score = score_native(scene, _to_candidate(q), native)
    pairs = score.get("pairs", [])
    if not pairs:
        return {"min": 0.0, "mean": 0.0, "n_pass": 0, "n": 0}
    ious = [p["iou"] for p in pairs]
    return {
        "min": min(ious),
        "mean": sum(ious) / len(ious),
        "n_pass": sum(1 for x in ious if x > 0.75),
        "n": len(ious),
    }


def diagnose(record, gt_record, cfg):
    K = np.asarray(record["K"], float)
    vr = np.asarray(record["vertices_xy"], float).reshape(-1, 2)
    cr = np.asarray(record["centers_xy"], float).reshape(-1, 2)
    gt_corners = np.asarray(gt_record["scene"]["corners_xy"], float)
    gt_centers = np.asarray(gt_record["scene"]["centers_xy"], float)

    scene = scene_from_gt(gt_record["scene"])
    native = prepare_native_gt(scene)

    budget = WorkBudget(cfg["system_solve_limit"], cfg["raw_root_limit"],
                        cfg["refine_limit"], cfg["local_seed_limit"])
    initial, diag = _generate_initial(vr, cr, K, budget, cfg.get("route_mode", "unique_omitted"))

    if not initial:
        return {"n_raw": 0, "best_corner_err_px": None, "best_center_err_px": None,
                "best_geo_rank": None, "nearest_iou": None, "refined_iou": None,
                "refine_ok": False, "diag": diag}

    ordered = sorted(initial, key=_rank)
    best_corner = float("inf")
    best_center = float("inf")
    best_rank = None
    best_item = None
    for rank, item in enumerate(ordered, 1):
        ce, te = _geo_err(item, gt_corners, gt_centers)
        if ce < best_corner:
            best_corner = ce
            best_center = te
            best_rank = rank
            best_item = item

    # Color-aware confirmation on the nearest root, then after direct refinement.
    nearest_iou = _iou_of(scene, native, best_item["q"])
    _, _, geometry = _modules()
    refined_iou = None
    refine_ok = False
    try:
        result = refine_state(best_item["q"], vr, cr, K, geometry,
                              vertex_sigma=3., center_sigma=3.,
                              saturation_radius_px=3., correct_radius_px=5.,
                              max_outer=cfg["max_outer"], max_nfev=cfg["max_nfev"])
        refine_ok = bool(result.success)
        if result.success:
            refined_iou = _iou_of(scene, native, result.q)
    except Exception:  # noqa: BLE001
        refine_ok = False

    return {
        "n_raw": len(initial),
        "best_corner_err_px": best_corner,
        "best_center_err_px": best_center,
        "best_geo_rank": best_rank,
        "nearest_iou": nearest_iou,
        "refined_iou": refined_iou,
        "refine_ok": refine_ok,
        "diag": diag,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input-dir", type=Path, required=True)
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    cfg = json.loads(args.config.read_text(encoding="utf-8"))
    gt, obs = {}, {}
    for line in (args.input_dir / "hidden_gt_eloc.jsonl").read_text(encoding="utf-8").splitlines():
        if line.strip():
            r = json.loads(line)
            gt[r["frame_key"]] = r
    for line in (args.input_dir / "observations_eloc.jsonl").read_text(encoding="utf-8").splitlines():
        if line.strip():
            r = json.loads(line)
            obs[r["frame_key"]] = r

    misses = []
    for line in (args.input_dir / "unverified_loo_diagnosis.jsonl").read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        if r["n_pass"] == 0 and r["max_min_iou"] < 0.65:
            misses.append(r["frame"])
    if args.limit:
        misses = misses[: args.limit]

    rows = []
    for key in misses:
        t0 = time.perf_counter()
        row = diagnose(obs[key], gt[key], cfg)
        row = {"frame": key, **row, "ms": 1000 * (time.perf_counter() - t0)}
        rows.append(row)
        print(json.dumps(row, ensure_ascii=False), flush=True)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
    print(f"wrote {args.output} ({len(rows)} frames)")


if __name__ == "__main__":
    main()
