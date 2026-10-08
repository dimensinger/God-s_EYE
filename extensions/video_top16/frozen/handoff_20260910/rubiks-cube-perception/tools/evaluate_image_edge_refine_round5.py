"""Replay the frozen 50-case DEVELOPMENT image-edge generator with a bounded adapter.

Images are ideal synthetic development images, not the user's real frames or
an independent GT renderer. This cannot establish real per-facelet acceptance.
"""
from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import sys
import time

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "test/pose"))

from core.pose.association import associate_keypoints
from core.pose.hypotheses import PoseState
from core.pose.image_edge_refine import ImageEdgeRefineConfig, refine_point_candidate_with_image_edges
from core.pose.refinement import project_state, refine_pose_known_association, so3_exp, visible_model_keypoint_ids
from core.pose.scheduler import BudgetMode, FrameBudget
import test_image_edge_pipeline as legacy


def make_case(index, rng):
    """Exact RNG operation order of legacy._run_case's uniform-outlier scenario."""
    axis = "xyz"[index % 3]
    truth = PoseState(so3_exp(rng.uniform(-.48, .48, size=3)),
        [rng.uniform(-.25, .25), rng.uniform(-.2, .2), rng.uniform(10.8, 13.5)],
        np.radians(rng.uniform(-28., 28., size=2)), axis, f"image-edge-{index}")
    image, mask, rendered = legacy._synthetic_current_image(truth)
    if image is None:
        raise RuntimeError("Development GT render indeterminate; do not silently skip its case")
    mode = ("dilate_2px", "erode_2px", "concave_occlusion")[index % 3]
    image, mask = legacy._perturb_mask_and_image(image, mask, mode, index)
    initial = PoseState(so3_exp(np.radians(rng.normal(0., .55, size=3))) @ truth.rotation,
        truth.translation + rng.normal(0., [.025, .025, .05]),
        truth.theta_rad + np.radians(rng.normal(0., .8, size=2)), axis, truth.facelet_state_id)
    candidates, _ = legacy._synthetic_candidates(truth, visible_model_keypoint_ids(truth),
        rng, 5., legacy.UNIFORM_OUTLIER_MASK_SCENARIO)
    return initial, candidates, image, mask, rendered, mode


def point_candidate(initial, candidates, budget):
    projections = project_state(initial, legacy.CAMERA, visible_model_keypoint_ids(initial),
                                prediction_covariance_px2=np.eye(2) * 36.)
    association = associate_keypoints(candidates, projections)
    point = refine_pose_known_association(initial, candidates, association, legacy.CAMERA, budget=budget)
    return point, association


def run_case(index, data, config, frame_deadline_ms=1000.):
    initial, candidates, image, mask, rendered, mode = data
    start = time.perf_counter()
    budget = FrameBudget(BudgetMode.WEAK, start, frame_deadline_ms, 4, 2)
    point, association = point_candidate(initial, candidates, budget)
    point_ms = (time.perf_counter() - start) * 1000.
    result = refine_point_candidate_with_image_edges(point, candidates, association, legacy.CAMERA,
        budget=budget, measurement_timestamp_s=4., image=image,
        visible_probability=mask, image_timestamp_s=4., mask_timestamp_s=4., config=config)
    complete_ms = (time.perf_counter() - start) * 1000.
    # Stop online measurements before GT rendering and analytic area comparison.
    frame_late = budget.deadline_exceeded
    before, ids, grazing, _ = legacy._minimum_required_iou(rendered, point.state)
    after, after_ids, after_grazing, _ = legacy._minimum_required_iou(rendered, result.selected.state)
    if ids != after_ids or grazing != after_grazing:
        raise AssertionError("GT evaluation set changed with predicted state")
    input_hash = hashlib.sha256(image.tobytes() + mask.tobytes() +
        np.array([c.xy_full_px for c in candidates]).tobytes()).hexdigest()
    return {"case_index": index, "input_sha256": input_hash, "mask_mode": mode,
        "status": result.status, "selected_stage": result.selected_stage,
        "point_status": point.status.value, "matched_point_count": len(association.matches),
        "edge_observation_count": len(result.edge_observations), "hint_count": result.hint_count,
        "joint_steps_attempted": result.joint_steps_attempted,
        "joint_steps_selected": result.joint_steps_selected,
        "joint_step_timings_ms": list(result.joint_step_timings_ms),
        "joint_initial_cost": result.joint_initial_cost, "joint_final_cost": result.joint_final_cost,
        "full_refinements_used": result.full_refinements_used,
        "frame_deadline_exceeded": frame_late, "added_window_exceeded": result.added_window_exceeded,
        "late_operation_count": result.late_operation_count,
        "min_iou_before_float64": before, "min_iou_after_float64": after,
        "gt_eval_count": len(ids), "gt_grazing_count": len(grazing),
        "strict_before": before is not None and before > .75,
        "strict_after": after is not None and after > .75,
        "timing_ms": {"point_setup": point_ms, "edge_added": result.added_ms,
                      "complete": complete_ms, **result.stage_timings_ms}}


def percentiles(values):
    return {"p50": float(np.percentile(values, 50)), "p95": float(np.percentile(values, 95)),
            "max": float(np.max(values))} if values else None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", type=int, default=50)
    parser.add_argument("--seed", type=int, default=20261401)
    parser.add_argument("--max-edges", type=int, default=8)
    parser.add_argument("--max-added-ms", type=float, default=5.)
    parser.add_argument("--max-joint-steps", type=int, default=2)
    parser.add_argument("--experimental-fast-hints", action="store_true")
    parser.add_argument("--exploratory-note", default="Initial controlled replay configuration")
    parser.add_argument("--frame-deadline-ms", type=float, default=1000.)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not 1 <= args.cases <= 50 or args.warmup < 0:
        parser.error("cases must be 1..50; warmup nonnegative")
    cv2.setNumThreads(1)
    config = ImageEdgeRefineConfig(max_edges=args.max_edges, max_added_ms=args.max_added_ms,
                                  max_joint_steps=args.max_joint_steps,
                                  experimental_fast_hints=args.experimental_fast_hints)
    rng = np.random.default_rng(args.seed)
    # This modest materialization is outside inference timing and retains exact
    # sample order. Only one HD image resides in the main measured loop at once.
    for _ in range(args.warmup):
        warm = make_case(0, np.random.default_rng(args.seed + 1))
        run_case(-1, warm, config, args.frame_deadline_ms)
    records = [run_case(index, make_case(index, rng), config, args.frame_deadline_ms)
               for index in range(args.cases)]
    prior_path = ROOT / "test/pose/output/p6_image_edge_uniform_outliers_mask_development50_20260911.json"
    previous = json.loads(prior_path.read_text(encoding="utf-8"))
    differences = [abs(row["min_iou_before_float64"] - old["min_iou_before_edge_float64"])
        for row, old in zip(records, previous["records"])
        if row["min_iou_before_float64"] is not None and old["min_iou_before_edge_float64"] is not None]
    same_seed = args.seed == previous["seed"]
    baseline_agrees = same_seed and len(differences) == len(records) and max(differences, default=0) < 1e-8
    report = {"schema": "round5-bounded-image-edge-development-v1", "seed": args.seed,
        "case_count": len(records), "config": asdict(config), "frame_deadline_ms": args.frame_deadline_ms,
        "opencv_threads": 1, "warmup_count": args.warmup,
        "configuration_selection_note": args.exploratory_note,
        "evidence": "Ideal synthetic development images; independent Gaussian sigma=5 per axis; uniform corner identity, soft center identities, two false corners and one false center; perturbed ideal mask. Not real images; not independent GT.",
        "initialization_scope": "Local-refinement ablation starts from a perturbed synthetic true pose: rotation sigma 0.55 degrees, translation sigma [0.025,0.025,0.05] model units and layer-angle sigma 0.8 degrees. This does not test unknown-correspondence cold start.",
        "metric_status": "FLOAT64_ANALYTIC_UNCERTIFIED", "final_iou_acceptance": False,
        "pose_metric_scope": "Legacy self-visible full facelet projections, without independent external-occluder GT or scrambled cumulative physical-ID permutations. This is a geometry-development ablation, not the final system-pass metric.",
        "budget_semantics": "Bounded atomic operations have soft wall-clock checks; no late operation can replace an earlier state. One shared edge-refinement reservation, at most two one-step LM continuations; no reassociation.",
        "prior_input_check": {"same_seed": same_seed, "point_baseline_matches_prior": baseline_agrees,
            "maximum_baseline_min_iou_difference": max(differences, default=None), "prior_report": str(prior_path)},
        "summary": {"strict_before": sum(r["strict_before"] for r in records),
            "strict_after": sum(r["strict_after"] for r in records),
            "min_iou_improved": sum(r["min_iou_after_float64"] > r["min_iou_before_float64"] for r in records),
            "min_iou_worsened": sum(r["min_iou_after_float64"] < r["min_iou_before_float64"] for r in records),
            "image_edge_selected": sum(r["selected_stage"] == "image_edges" for r in records),
            "status_counts": dict(Counter(r["status"] for r in records)),
            "added_window_exceeded_count": sum(r["added_window_exceeded"] for r in records),
            "late_operation_count": sum(r["late_operation_count"] for r in records),
            "joint_single_step_ms": percentiles([value for row in records for value in row["joint_step_timings_ms"]]),
            "maximum_full_refinements_used": max(r["full_refinements_used"] for r in records),
            "timing_ms": {key: percentiles([r["timing_ms"].get(key, 0.) for r in records])
                          for key in ("point_setup", "edge_added", "complete", "hints_ms", "search_ms", "bridge_ms", "joint_ms")}},
        "records": records,
        "source_sha256": {str(path.relative_to(ROOT)): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in (Path(__file__), ROOT / "core/pose/image_edge_refine.py", Path(legacy.__file__),
                         ROOT / "core/perception/grid_hints_fast_round5.py", ROOT / "core/perception/grid_hints.py")}}
    report["summary"]["added_p95_target_5ms_pass"] = report["summary"]["timing_ms"]["edge_added"]["p95"] <= 5.
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(args.output), "summary": report["summary"],
                      "prior_input_check": report["prior_input_check"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
