"""Offline diagnostic: inspect a wider existing P3P pool before any refinement."""
import json
from concurrent.futures import ProcessPoolExecutor, as_completed

from tools.pose_joint_error.run_p3_baseline import sub_observation
from tools.pose_mixed_joint.judge_cache import MemoJudge
from tools.pose_speedup_v01.surface_guard import SurfaceGuard

from .phase00 import LEGACY, ROOT, lines

DATA = LEGACY / "artifacts/pose_mixed_joint_v1/20260923_run001/p0/consistent_visibility_500_v1"
OUT = ROOT / "artifacts/pose_speedup_v03/20260925_run001/phase04/pretraining_diagnosis"
KEYS = (
    "realistic_joint500:0036", "realistic_joint500:0311",
    "realistic_joint500:0161", "realistic_joint500:0426",
    "realistic_joint500:0287", "realistic_joint500:0247",
    "realistic_joint500:0431", "realistic_joint500:0190",
)


def worker(task):
    record, truth = task
    from tools.pose_mixed_joint import mixed_initializers as mixed
    from tools.pose_speedup_v02 import layer_geometry, visibility_prepared
    boxes = record.get("observed_rois", [])
    if len(boxes) != 1:
        return dict(frame_key=record["frame_key"], status="UNSUPPORTED_ROI_COUNT")
    sub = sub_observation(record, boxes[0])
    if len(sub["centers_xy"]) == 0:
        return dict(frame_key=record["frame_key"], status="NO_CENTERS")
    original = mixed._select_bounded_diverse_impl
    mixed._select_bounded_diverse_impl = lambda items, **kwargs: list(items)
    try:
        with layer_geometry.enabled(), visibility_prepared.enabled():
            result = mixed.generate_mixed(sub, dict(p3p_limit=32, proposal_limit=256,
                raw_full_checks=48, full_checks_limit=128, refine_seeds=0,
                final_limit=16))
    finally:
        mixed._select_bounded_diverse_impl = original
    oracle = MemoJudge(truth)
    guard = SurfaceGuard()
    first = None
    qualified = 0
    for index, candidate in enumerate(result["candidates"], 1):
        if not guard.valid(candidate, "offline_probe"):
            continue
        outcome = oracle(dict(candidates=[candidate]))["candidates"][0]
        qualified += bool(outcome["bbox_pass"])
        if outcome["pass_all"]:
            first = index
            break
    return dict(frame_key=record["frame_key"], status="COMPLETE",
                checked_pool=len(result["candidates"]),
                before_refinement_hit=first is not None, first_hit=first,
                bbox_qualified_before_first_hit=qualified,
                work_counts=result["work_counts"],
                offline_gt_used_only_after_proposals=True)


def main():
    records = {x["frame_key"]: x for x in lines(DATA / "observations.jsonl")}
    truths = {x["frame_key"]: x for x in lines(DATA / "hidden_gt.jsonl")}
    if any(k not in records or k not in truths for k in KEYS):
        raise RuntimeError("Diagnostic keys missing")
    OUT.mkdir(parents=True, exist_ok=True)
    results = {}
    with ProcessPoolExecutor(max_workers=4) as pool:
        futures = {pool.submit(worker, (records[key], truths[key])): key for key in KEYS}
        for future in as_completed(futures):
            result = future.result()
            results[result["frame_key"]] = result
            print(f"Wide-pool diagnosis {len(results)}/{len(KEYS)}", flush=True)
    rows = [results[key] for key in KEYS]
    (OUT / "results.json").write_text(json.dumps(rows, ensure_ascii=False, indent=2)+"\n")
    summary = dict(frames=len(rows), hits_before_refinement=sum(x.get("before_refinement_hit", False) for x in rows),
                   no_centers=sum(x["status"] == "NO_CENTERS" for x in rows),
                   note="Offline wider-pool diagnosis only; not a G1 accuracy or timing result")
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2)+"\n")
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
