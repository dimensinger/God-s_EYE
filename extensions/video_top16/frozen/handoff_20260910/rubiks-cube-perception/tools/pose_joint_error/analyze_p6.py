from __future__ import annotations
import argparse
import json
import math
from collections import defaultdict
from pathlib import Path


def rows(path):
    with Path(path).open(encoding="utf-8") as f:
        return [json.loads(x) for x in f if x.strip()]


def wilson(hits, n, z=1.959963984540054):
    if not n:
        return [None, None]
    p = hits / n
    d = 1.0 + z*z/n
    c = (p + z*z/(2*n)) / d
    m = z * math.sqrt(p*(1-p)/n + z*z/(4*n*n)) / d
    return [c-m, c+m]


def summarize(items, key):
    out = {}
    groups = defaultdict(list)
    for row in items:
        groups[str(row[key])].append(row)
    for name, group in sorted(groups.items()):
        h = sum(x["hit"] for x in group)
        out[name] = {"hits": h, "n": len(group), "rate": h/len(group),
                     "wilson95": wilson(h, len(group))}
    return out
def supplement_bin(frac):
    if frac == 0: return "0"
    if frac <= .25: return "<=25%"
    if frac <= .5: return "25-50%"
    return ">50%"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--run-id", default="20260922_run001")
    args = ap.parse_args()
    run = Path(args.root) / "artifacts/pose_joint_error_v1" / args.run_id
    migration = rows(run / "p2/confirmation/migration_rows.jsonl")
    judge = {r["frame_key"]: r for r in rows(
        run / "p6/judge_B0_J_empirical_v1/rows.jsonl")}
    predictions = {r["frame_key"]: r for r in rows(
        run / "p6/solve_B0/predictions.jsonl")}

    lo, hi = 423.57407852700334, 780.0
    items = []
    for m in migration:
        key = "confirmation:%04d:J_empirical_v1" % int(m["scene_index"])
        j = judge[key]
        pred = predictions[key]
        frac = len(m.get("supplements", [])) / max(int(m["target_point_count"]), 1)
        scale = float(m["target_roi_sqrt_area"])
        items.append({
            "frame_key": key,
            "hit": j["state"] == "VERIFIED_HIT",
            "source_video": str(m.get("source_video_id")),
            "scale_coverage": "in_real_minmax" if lo <= scale <= hi else "outside_real_minmax",
            "supplement_bin": supplement_bin(frac),
            "supplement_fraction": frac,
            "source_zero_box": bool(m.get("source_zero_box")),
            "source_zero_point": bool(m.get("source_zero_point")),
            "solver_status": pred.get("status"),
            "observed_points": pred.get("observed_point_count"),
        })
    hits = sum(x["hit"] for x in items)
    result = {
        "official": {
            "hits": hits, "n": len(items), "rate": hits/len(items),
            "wilson95": wilson(hits, len(items)),
            "required_hits": 385,
            "strictly_over_75_percent": hits >= 385,
        },
        "by_scale_coverage": summarize(items, "scale_coverage"),
        "by_supplement_fraction": summarize(items, "supplement_bin"),
        "by_source_video": summarize(items, "source_video"),
        "by_solver_status": summarize(items, "solver_status"),
        "zero_box_source": {
            "hits": sum(x["hit"] for x in items if x["source_zero_box"]),
            "n": sum(x["source_zero_box"] for x in items),
        },
        "zero_point_source": {
            "hits": sum(x["hit"] for x in items if x["source_zero_point"]),
            "n": sum(x["source_zero_point"] for x in items),
        },
        "audit_new_hit_not_added_to_main": sum(
            bool(judge[x["frame_key"]].get("audit_new_hit")) for x in items),
        "per_frame": items,
    }
    out = run / "p6/acceptance_analysis.json"
    out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in result.items() if k != "per_frame"}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
