from __future__ import annotations
import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from tools.top64_uniform_error.generator_adapter import scene_from_gt
from tools.top64_uniform_error.recall_v2 import iou_layer
from tools.top64_uniform_error.recall_v2.geometry_metric import (
    candidate_geometry_state, gt_keypoint_error,
)


def rows(path):
    with Path(path).open(encoding="utf-8") as f:
        return [json.loads(x) for x in f if x.strip()]


def candidate_from_trace(r):
    return {
        "candidate_id": r["candidate_id"],
        "rank": r.get("rank"),
        "rvec": r["rvec"], "tvec": r["tvec"], "axis": "z",
        "theta1_deg": r["theta1_deg"], "theta2_deg": r["theta2_deg"],
        "source": r.get("source"),
    }


def exact_pass(scene, prepared, candidate):
    score = iou_layer.score_candidate(scene, candidate, prepared)
    return bool(score.get("pass")), score
def diagnose_group(run, group):
    p3 = run / "p3"
    judge = rows(p3 / ("judge_B0_" + group) / "rows.jsonl")
    failed = {r["frame_key"]: r for r in judge if r["state"] != "VERIFIED_HIT"}
    gt = {r["frame_key"]: r for r in rows(
        run / "p2/development" / group / "hidden_gt.jsonl")}
    trace_dir = p3 / ("B0_" + group)
    trace_name = "trace_repaired" if (trace_dir / "trace_repaired").exists() else "trace"
    trace = rows(trace_dir / trace_name / "S6_final_selection.jsonl")
    by_frame = defaultdict(dict)
    for r in trace:
        key = r.get("frame_key")
        if key not in failed or not r.get("in_legal_pool") or "candidate_id" not in r:
            continue
        by_frame[key].setdefault(r["candidate_id"], r)

    output = []
    for key, jrow in failed.items():
        scene = scene_from_gt(gt[key]["scene"])
        prepared = iou_layer.prepare_gt(scene, scales=(1,))
        scored = []
        for tr in by_frame.get(key, {}).values():
            c = candidate_from_trace(tr)
            state = candidate_geometry_state(c, scene.K)
            if not state["valid"]:
                continue
            err = gt_keypoint_error(
                state["corners_xy"], state["centers_xy"],
                gt[key]["scene"]["corners_xy"], gt[key]["scene"]["centers_xy"])
            scored.append((float(err["e_gt"]), c, tr))
        scored.sort(key=lambda x: (x[0], str(x[1]["candidate_id"])))
        selected = [x for x in scored if x[2].get("decision") == "SELECTED"]
        selected.sort(key=lambda x: (int(x[2].get("rank") or 999), x[0]))
        top16_passes = []
        for e, c, tr in selected:
            ok, score = exact_pass(scene, prepared, c)
            if ok:
                top16_passes.append((e, c, tr, score))
        pool_passes = []
        if not top16_passes:
            selected_ids = {x[1]["candidate_id"] for x in selected}
            probe = [x for x in scored if x[1]["candidate_id"] not in selected_ids][:4]
            for e, c, tr in probe:
                ok, score = exact_pass(scene, prepared, c)
                if ok:
                    pool_passes.append((e, c, tr, score))

        best_pool = scored[0][0] if scored else None
        best_top16 = min((x[0] for x in selected), default=None)
        if top16_passes:
            category = "TOP16_CORRECT_NOT_MAIN_VERIFIED"
        elif pool_passes:
            category = "POOL_ONLY_CORRECT"
        elif best_pool is not None and best_pool <= 5.0:
            category = "POOL_NEAR_GT_NO_EXACT_PASS_IN_PROBE"
        else:
            category = "CANDIDATE_GENERATION_GAP"

        fit = jrow.get("observation_fit") or {}
        output.append({
            "group": group, "frame_key": key, "category": category,
            "observed_points": fit.get("total_observed"),
            "support_max": fit.get("support_max"),
            "top16_best_e_gt_px": best_top16,
            "pool_best_e_gt_px": best_pool,
            "top16_exact_pass_count": len(top16_passes),
            "pool_probe_exact_pass_count": len(pool_passes),
            "first_top16_exact_pass_rank": (
                int(top16_passes[0][2].get("rank")) if top16_passes else None),
            "first_pool_exact_pass_candidate": (
                pool_passes[0][1]["candidate_id"] if pool_passes else None),
            "legal_pool_candidates": len(scored),
            "main_budget_ids": ",".join(
                (jrow.get("white_model") or {}).get("budget_candidate_ids", [])),
        })
    return output


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--run-id", default="20260922_run001")
    args = ap.parse_args()
    run = Path(args.root) / "artifacts/pose_joint_error_v1" / args.run_id
    output = diagnose_group(run, "C0") + diagnose_group(run, "J_empirical_v1")
    out = run / "p3/failure_breakdown.csv"
    fields = list(output[0].keys()) if output else []
    with out.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader(); writer.writerows(output)
    counts = {}
    for row in output:
        key = row["group"] + ":" + row["category"]
        counts[key] = counts.get(key, 0) + 1
    summary = {"rows": len(output), "categories": counts}
    (run / "p3/failure_diagnostic_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
