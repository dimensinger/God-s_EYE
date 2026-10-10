"""Geometric re-evaluation of predictions (colour-blind).

Retired from the formal acceptance entry point by the GTR-v1 plan section 2.1 --
its greedy matching is not the section 1.3 minimax metric -- and kept for
historical replay.  The replacement is ``recall_v2/evaluation.py`` with
``recall_v2/geometry_metric.py``.

The solver's job at this stage is *geometric*: does the emitted candidate set
contain a pose whose projected wireframe (corners + centres) matches the true
wireframe, ignoring which sticker is which colour.  This complements the
colour-aware facelet-IoU evaluator, which answers a different (downstream)
question.

Two per-frame signals are computed over every emitted candidate (16 per frame
since the 2026-09-17 contract, 64 before):

  * fit-to-observation: does any candidate match *all* observed keypoints
    (observation_support == total) with ~zero cost?  This is what the solver
    itself optimises.
  * fit-to-GT: min over candidates of max(corner_err, centre_err), where each
    err is the unordered nearest-neighbour distance (px) between the
    candidate's projected model points and the GT's clean projection.  This is
    the colour-blind "is the true pose present" measure.

No production source is modified.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from tools.a192_pose_iou_validation.robust_d4_refine import project_state

from .solver import _modules


def _greedy_match(A, B):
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--predictions", type=Path, required=True)
    ap.add_argument("--gt", type=Path, required=True)
    ap.add_argument("--observations", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()

    gt, obs = {}, {}
    for line in args.gt.read_text(encoding="utf-8").splitlines():
        if line.strip():
            r = json.loads(line)
            gt[r["frame_key"]] = r
    for line in args.observations.read_text(encoding="utf-8").splitlines():
        if line.strip():
            r = json.loads(line)
            obs[r["frame_key"]] = r

    _, _, geometry = _modules()

    rows = []
    for line in args.predictions.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        key = rec["frame_key"]
        candidates = rec["candidates"]
        scene = gt[key]["scene"]
        K = np.asarray(scene["K"], float)
        gt_corners = np.asarray(scene["corners_xy"], float)
        gt_centers = np.asarray(scene["centers_xy"], float)
        total = len(obs[key]["vertices_xy"]) + len(obs[key]["centers_xy"])

        best_geo = float("inf")
        support_max = 0
        exact = False
        for c in candidates:
            q = np.array(c["rvec"] + c["tvec"]
                         + [np.radians(c["theta1_deg"]), np.radians(c["theta2_deg"])])
            pv, pc = project_state(q, K, geometry)
            geo = max(_greedy_match(pv, gt_corners), _greedy_match(pc, gt_centers))
            if geo < best_geo:
                best_geo = geo
            support_max = max(support_max, c["observation_support"])
            if c["observation_support"] == total and c["point_cost"] < 1e-6:
                exact = True

        rows.append({"frame_key": key, "total": total, "support_max": support_max,
                     "support_full": support_max == total, "exact": exact,
                     "best_geo_err_px": best_geo})

    n = len(rows)
    geo = np.asarray([r["best_geo_err_px"] for r in rows], float)

    def rate(fn):
        return sum(1 for r in rows if fn(r)) / n

    summary = {
        "frames": n,
        "support_full_rate": rate(lambda r: r["support_full"]),
        "exact_rate": rate(lambda r: r["exact"]),
        "geo_err_p50_p95_max": np.quantile(geo, [0.5, 0.95, 1.0]).tolist() if n else [],
        "geo_err_le_1px": rate(lambda r: r["best_geo_err_px"] <= 1.0),
        "geo_err_le_3px": rate(lambda r: r["best_geo_err_px"] <= 3.0),
        "geo_err_le_5px": rate(lambda r: r["best_geo_err_px"] <= 5.0),
    }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False, separators=(",", ":")) + "\n")
    (args.output.with_suffix(".summary.json")).write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
