from __future__ import annotations
import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np


def rows(path):
    with Path(path).open(encoding="utf-8") as f:
        return [json.loads(x) for x in f if x.strip()]


def real_scale_ranges(run):
    frames = rows(run / "p1/frame_error_bank.jsonl")
    values = defaultdict(list)
    for frame in frames:
        split = frame.get("split")
        for inst in frame.get("instances", []):
            roi = inst.get("roi")
            if inst.get("association_relation") != "ASSOCIATED" or not roi:
                continue
            values[split].append(
                float(np.sqrt(float(roi["width"]) * float(roi["height"]))))
    return {
        split: {
            "n": len(v),
            "min": float(np.min(v)), "max": float(np.max(v)),
            "p05": float(np.percentile(v, 5)), "p50": float(np.percentile(v, 50)),
            "p95": float(np.percentile(v, 95)),
        }
        for split, v in values.items() if v
    }
def grouped_rate(items, key):
    groups = defaultdict(lambda: [0, 0])
    for row in items:
        groups[row[key]][1] += 1
        groups[row[key]][0] += int(row["hit"])
    return {
        str(k): {"hits": v[0], "n": v[1], "rate": v[0] / v[1] if v[1] else None}
        for k, v in sorted(groups.items(), key=lambda x: str(x[0]))
    }


def supplement_bin(frac):
    if frac == 0: return "0"
    if frac <= .25: return "(0,0.25]"
    if frac <= .5: return "(0.25,0.5]"
    return ">0.5"


def analyze_development(run, judge_dir):
    migration = rows(run / "p2/development/migration_rows.jsonl")
    judge = {r["frame_key"]: r for r in rows(judge_dir / "rows.jsonl")}
    ranges = real_scale_ranges(run)
    lo = ranges["development"]["min"]
    hi = ranges["development"]["max"]
    items = []
    supplement_reasons = Counter()
    for m in migration:
        key = "development:%04d:J_empirical_v1" % int(m["scene_index"])
        jr = judge[key]
        n_sup = len(m.get("supplements", []))
        target = int(m.get("target_point_count", 0))
        frac = n_sup / target if target else 0.0
        for s in m.get("supplements", []):
            supplement_reasons[s.get("reason", "UNKNOWN")] += 1
        scale = float(m["target_roi_sqrt_area"])
        items.append({
            "scene_index": int(m["scene_index"]),
            "frame_key": key,
            "hit": jr["state"] == "VERIFIED_HIT",
            "scale": scale,
            "scale_coverage": "in_real_minmax" if lo <= scale <= hi else "outside_real_minmax",
            "supplement_count": n_sup,
            "supplement_fraction": frac,
            "supplement_bin": supplement_bin(frac),
            "direct_issue_count": len(m.get("direct_correspondence_issues", [])),
            "source_video_id": str(m.get("source_video_id")),
        })
    return {
        "judge": str(judge_dir),
        "real_development_scale": ranges["development"],
        "real_confirmation_scale": ranges.get("confirmation"),
        "simulation_scale": {
            "min": min(x["scale"] for x in items),
            "max": max(x["scale"] for x in items),
            "in_real_minmax": sum(x["scale_coverage"] == "in_real_minmax" for x in items),
            "outside_real_minmax": sum(x["scale_coverage"] == "outside_real_minmax" for x in items),
        },
        "success_by_scale_coverage": grouped_rate(items, "scale_coverage"),
        "success_by_supplement_fraction": grouped_rate(items, "supplement_bin"),
        "supplement_reasons": dict(supplement_reasons),
        "supplement_points": sum(x["supplement_count"] for x in items),
        "target_points": sum(
            int(m.get("target_point_count", 0)) for m in migration),
        "scenes_with_supplement": sum(x["supplement_count"] > 0 for x in items),
        "per_scene": items,
    }


def confirmation_coverage(run):
    migration = rows(run / "p2/confirmation/migration_rows.jsonl")
    ranges = real_scale_ranges(run)
    rr = ranges["confirmation"]
    vals = [float(m["target_roi_sqrt_area"]) for m in migration]
    return {
        "real_confirmation_scale": rr,
        "simulation_scale": {
            "n": len(vals), "min": min(vals), "max": max(vals),
            "p50": float(np.percentile(vals, 50)),
            "p95": float(np.percentile(vals, 95)),
        },
        "in_real_minmax": sum(rr["min"] <= x <= rr["max"] for x in vals),
        "outside_real_minmax": sum(not (rr["min"] <= x <= rr["max"]) for x in vals),
        "supplement_points": sum(len(m.get("supplements", [])) for m in migration),
        "target_points": sum(int(m.get("target_point_count", 0)) for m in migration),
        "scenes_with_supplement": sum(bool(m.get("supplements")) for m in migration),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--run-id", default="20260922_run001")
    ap.add_argument("--judge", default="p3/judge_B0_J_empirical_v1")
    args = ap.parse_args()
    run = Path(args.root) / "artifacts/pose_joint_error_v1" / args.run_id
    result = {
        "development": analyze_development(run, run / args.judge),
        "confirmation_precheck": confirmation_coverage(run),
    }
    out = run / "p2/assumption_analysis.json"
    out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "dev_scale": result["development"]["success_by_scale_coverage"],
        "dev_supplement": result["development"]["success_by_supplement_fraction"],
        "confirmation_precheck": result["confirmation_precheck"],
    }))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
