from __future__ import annotations
import json
from collections import defaultdict
from pathlib import Path

from tools.top64_uniform_error.generator_adapter import scene_from_gt
from tools.top64_uniform_error.recall_v2 import iou_layer

ROOT = Path(__file__).resolve().parents[2]
RUN = ROOT / "artifacts/pose_joint_error_v1/20260922_run001"
TARGETS = {"development:0041:C0", "development:0044:C0"}


def rows(path):
    with path.open(encoding="utf-8") as f:
        return [json.loads(x) for x in f if x.strip()]


gt = {r["frame_key"]: r for r in rows(
    RUN / "p2/development/C0/hidden_gt.jsonl") if r["frame_key"] in TARGETS}
trace = rows(RUN / "p3/B0_C0/trace/S6_final_selection.jsonl")
grouped = defaultdict(dict)
for r in trace:
    if r.get("frame_key") not in TARGETS or not r.get("in_legal_pool"):
        continue
    if "candidate_id" not in r:
        continue
    grouped[r["frame_key"]].setdefault(r["candidate_id"], r)
result = {}
for key in sorted(TARGETS):
    scene = scene_from_gt(gt[key]["scene"])
    prepared = iou_layer.prepare_gt(scene, scales=(1,))
    checked = 0
    hits = []
    for r in grouped[key].values():
        candidate = {
            "candidate_id": r["candidate_id"],
            "rank": r.get("rank"),
            "rvec": r["rvec"], "tvec": r["tvec"], "axis": "z",
            "theta1_deg": r["theta1_deg"],
            "theta2_deg": r["theta2_deg"],
        }
        score = iou_layer.score_candidate(scene, candidate, prepared)
        checked += 1
        if score.get("pass"):
            hits.append({
                "candidate_id": r["candidate_id"],
                "selected": r.get("decision") == "SELECTED",
                "rank": r.get("rank"),
                "min_iou": score.get("min_iou"),
            })
    result[key] = {
        "legal_candidates_checked": checked,
        "exact_iou_hits": hits,
        "has_any_exact_hit": bool(hits),
    }
out = RUN / "p3/c0_full_pool_check.json"
out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
print(json.dumps(result))
