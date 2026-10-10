#!/usr/bin/env python3
"""Evaluate point checkpoints on immutable v1 predicted crops and original masks.

Only the point head runs. Original locator and segmentation outputs are reused
from their hashed full-development evaluation, so every candidate receives the
same original pixels and every missed cube remains in the denominator. Both
conventional best.pt and localization-selected best_points.pt are reported.
"""
from __future__ import annotations

import argparse
from copy import deepcopy
import json
from pathlib import Path
import sys
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
from tools import evaluate_cube_cascade as e
from tools import compare_cube_cascade_evaluations as c


PROFILES = ("roi_finetune", "roi_distill")


def json_write(path: Path, value):
    with path.open("x", encoding="utf-8") as stream:
        stream.write(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


def inspect_inputs(args):
    baseline, baseline_rows = c.read_evaluation(args.frozen_baseline)
    v1, v1_rows = c.read_evaluation(args.v1_evaluation)
    # This checks configurations, exact integer crops, GT counts, summary
    # consistency and hashes; v1 originally used a different segmentation head.
    c.compare(args.v1_evaluation, args.frozen_baseline)
    records = [json.loads(line) for line in args.manifest.read_text(encoding="utf-8").splitlines() if line.strip()]
    development, coverage = e.select_development(records)
    c.require(coverage["evaluated_count"] == 412 and coverage["scope"].startswith("FULL_DEVELOPMENT"), "full grouped 412-frame development manifest required")
    c.require(e.sha256_file(args.manifest) == baseline["manifest"]["sha256"], "source manifest differs from frozen evaluation")
    c.require({str(r["sample_id"]) for r in development} == set(baseline_rows), "source manifest frame IDs differ")
    exposure = json.loads(args.exposure_audit.read_text(encoding="utf-8"))
    c.require(exposure.get("schema") == "cube-original-model-development-exposure-v1", "unknown exposure audit schema")
    c.require(exposure.get("all_referenced_files_readable") is True, "original exposure audit incomplete")
    c.require(exposure["source_manifest"]["sha256"] == baseline["manifest"]["sha256"], "exposure audit source differs")
    c.require(exposure["original_model_provenance"]["original_checkpoint_sha256"] == baseline["models"]["points"]["sha256"], "exposure audit is for a different original point model")
    c.require({str(r["sample_id"]) for r in exposure["frames"]} == set(baseline_rows), "exposure audit frame IDs differ")
    descriptors = {name: {"path": str(getattr(args, name)), "sha256": e.sha256_file(getattr(args, name))}
                   for name in ("best", "best_points")}
    plan = {"schema": "cube-points-alignment-evaluation-plan-v1", "profile": args.profile,
            "full_development_count": 412, "checkpoints": descriptors,
            "identical_checkpoint_hashes": descriptors["best"]["sha256"] == descriptors["best_points"]["sha256"],
            "source_manifest_sha256": baseline["manifest"]["sha256"],
            "frozen_baseline_summary_sha256": e.sha256_file(args.frozen_baseline / "summary.json"),
            "frozen_baseline_frames_sha256": baseline["frames_sha256"],
            "v1_summary_sha256": e.sha256_file(args.v1_evaluation / "summary.json"),
            "exposure_audit_sha256": e.sha256_file(args.exposure_audit),
            "original_exposure": exposure["summary"],
            "original_reference_scope": "HISTORICALLY_EXPOSED_REFERENCE_NOT_FAIR_UNSEEN_GENERALIZATION_COMPARATOR",
            "execution": "point model only; immutable original locator ROI and original segmentation outputs reused",
            "quality_scope": "REAL_DEVELOPMENT_VISION_COMPONENTS_ONLY", "facelet_acceptance": "NOT_EVALUATED",
            "checkpoint_selection": {"best": "CONVENTIONAL_TRAINER_SELECTION", "best_points": "LOCALIZATION_OBJECTIVE_SELECTION"}}
    return plan, development, baseline, baseline_rows, v1, v1_rows


def infer_frame(model, frame, frozen_row, record, config, device):
    """Infer every frozen crop, retaining all GT and never consulting GT ROIs."""
    points = []
    mapping = {0: "center", 1: "vertex"}
    for roi in frozen_row["predicted_rois"]:
        x0, y0, x1, y1 = roi["roi_xyxy"]
        h, w = frame.shape[:2]
        c.require(0 <= x0 < x1 <= w and 0 <= y0 < y1 <= h, "frozen crop outside original image")
        crop = np.ascontiguousarray(frame[y0:y1, x0:x1])
        prediction = model.predict(crop, imgsz=config["roi_size"], conf=config["confidence"],
                                   device=device, verbose=False, rect=False, iou=.7,
                                   half=False, retina_masks=False, max_det=300)[0]
        for box in e.result_boxes(prediction):
            c.require(box["class_id"] in mapping, "unexpected point class")
            xy = (np.asarray(box["xyxy"][:2]) + box["xyxy"][2:]) / 2 + [x0, y0]
            c.require(np.isfinite(xy).all() and x0 <= xy[0] <= x1 and y0 <= xy[1] <= y1, "point not restored to original crop coordinates")
            points.append({"kind": mapping[box["class_id"]], "xy_full": xy.tolist(),
                           "confidence": box["confidence"], "crop_id": roi["crop_id"]})
    merged = e.deduplicate_points(points, config["point_dedupe_px"])
    row = deepcopy(frozen_row)
    row["predicted_points"] = merged
    row["point_metrics"] = {kind: e.match_points([p["xy_original_px"] for p in record["points"] if p["kind"] == kind],
                                                [p["xy_full"] for p in merged if p["kind"] == kind]) for kind in e.KINDS}
    row["raw_point_prediction_count"] = len(points)
    row["cross_crop_duplicate_removed_count"] = len(points) - len(merged)
    row.pop("timing_ms", None)
    row["frozen_components_reused"] = ["locator", "segmentation"]
    return row


def emit_evaluation(directory, rows, baseline, checkpoint, manifest, device, profile, selection, reuse_source):
    directory.mkdir(parents=True, exist_ok=False)
    frames = directory / "frames.jsonl"
    with frames.open("x", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
    summary = deepcopy(baseline)
    summary["configuration"].update(points=checkpoint["path"], point_class_map="0:center,1:vertex",
                                     output=str(directory), device=device)
    summary["models"]["points"] = checkpoint
    summary["manifest"]["path"] = str(manifest)
    summary["metrics"] = e.aggregate(rows)
    summary["frames_sha256"] = e.sha256_file(frames)
    summary["frozen_evaluation"] = {"profile": profile, "selection": selection,
                                     "components_reused": ["locator", "segmentation"], "point_reuse_source": reuse_source}
    times = [r["point_inference_ms"] for r in rows if "point_inference_ms" in r]
    summary["timing"] = {"device": device, "scope": "POINT_ONLY_OFFLINE_DIAGNOSTIC_CACHED_LOCATOR_AND_MASKS_NO_CASCADE_LATENCY",
                         "notebook_cpu_speed_acceptance": False, "point_inference_ms": e.percentiles(times),
                         "fresh_cascade_ms": None}
    e.write_json(directory / "summary.json", summary)
    return summary


def video_metrics(rows):
    videos = sorted({str(r["video_id"]) for r in rows})
    return {video: e.aggregate([r for r in rows if str(r["video_id"]) == video])["points"] for video in videos}


def evaluate_profile(args):
    plan, development, baseline, frozen, v1, v1_rows = inspect_inputs(args)
    if args.review_only:
        print(json.dumps(plan, ensure_ascii=False, indent=2))
        return plan
    import torch
    from ultralytics import YOLO
    c.require(not args.output.exists(), "choose a new output directory")
    args.output.mkdir(parents=True, exist_ok=False)
    json_write(args.output / "evaluation_plan.json", plan)
    torch.set_num_threads(args.threads)
    shared_v1 = []
    for record in development:
        sid = str(record["sample_id"])
        row = deepcopy(frozen[sid])
        for key in ("point_metrics", "predicted_points", "raw_point_prediction_count", "cross_crop_duplicate_removed_count"):
            row[key] = deepcopy(v1_rows[sid][key])
        row.pop("timing_ms", None)
        row["frozen_components_reused"] = ["locator", "segmentation", "v1_points"]
        shared_v1.append(row)
    emit_evaluation(args.output / "round2_B_reference", shared_v1, baseline, v1["models"]["points"],
                    args.manifest, args.device, "round2_B_reference", "CONVENTIONAL_TRAINER_SELECTION", str(args.v1_evaluation))
    reader, cache, evaluations = e.ImageReader(args.manifest.parent), {}, {}
    try:
        for selection in ("best", "best_points"):
            descriptor = plan["checkpoints"][selection]
            if descriptor["sha256"] in cache:
                rows, reuse_source = cache[descriptor["sha256"]]
            else:
                model = YOLO(descriptor["path"])
                names = {int(k): str(v).lower() for k, v in model.names.items()}
                c.require(names == {0: "center", 1: "vertex"}, "point checkpoint must have exactly center/vertex classes")
                rows, reuse_source = [], None
                for index, record in enumerate(development):
                    frame = reader.read(record)
                    start = perf_counter()
                    row = infer_frame(model, frame, frozen[str(record["sample_id"])], record, baseline["configuration"], args.device)
                    row["point_inference_ms"] = (perf_counter() - start) * 1000
                    rows.append(row)
                    if (index + 1) % 25 == 0:
                        print(json.dumps({"profile": args.profile, "selection": selection, "evaluated": index + 1, "total": 412}), flush=True)
                del model
                cache[descriptor["sha256"]] = (rows, selection)
            directory = args.output / selection
            emit_evaluation(directory, rows, baseline, descriptor, args.manifest, args.device, args.profile, selection, reuse_source)
            original_comparison = c.compare(directory, args.frozen_baseline)
            original_comparison["original_reference_exposure"] = plan["original_exposure"]
            original_comparison["original_reference_scope"] = plan["original_reference_scope"]
            json_write(args.output / (selection + "_vs_original.json"), original_comparison)
            json_write(args.output / (selection + "_vs_round2_B.json"), c.compare(directory, args.output / "round2_B_reference"))
            evaluations[selection] = {"checkpoint": descriptor, "selection": plan["checkpoint_selection"][selection],
                                      "point_inference_reused_from": reuse_source, "point_metrics": e.aggregate(rows)["points"],
                                      "by_video": video_metrics(rows), "directory": str(directory),
                                      "summary_sha256": e.sha256_file(directory / "summary.json"),
                                      "frames_sha256": e.sha256_file(directory / "frames.jsonl")}
    finally:
        reader.close()
    json_write(args.output / "best_points_vs_best.json", c.compare(args.output / "best_points", args.output / "best"))
    report = {"schema": "cube-points-alignment-profile-report-v1", "status": "COMPLETED_COMPONENTS_ONLY",
              "profile": args.profile, "plan": plan, "evaluations": evaluations,
              "reference_by_video": {"original_exposed": video_metrics(list(frozen.values())), "v1": video_metrics(shared_v1)},
              "facelet_acceptance": "NOT_EVALUATED", "notebook_latency_acceptance": "NOT_EVALUATED",
              "limitations": ["Original model was historically exposed to this development image set; its scores are not a fair unseen-image generalization comparator.",
                              "Both conventional and localization-selected checkpoints are shown; this development set is reused for selection and is not a blind test.",
                              "Locator and segmentation are cached. No complete cascade speed is measured."]}
    json_write(args.output / "profile_report.json", report)
    print(json.dumps({"status": report["status"], "profile": args.profile, "evaluations": evaluations}, ensure_ascii=False), flush=True)
    return report


def compare_profiles(args):
    a = json.loads((args.roi_finetune / "profile_report.json").read_text(encoding="utf-8"))
    b = json.loads((args.roi_distill / "profile_report.json").read_text(encoding="utf-8"))
    c.require(a["profile"] == "roi_finetune" and b["profile"] == "roi_distill", "profile identities differ")
    c.require(a["status"] == b["status"] == "COMPLETED_COMPONENTS_ONLY", "profile evaluation incomplete")
    for key in ("source_manifest_sha256", "frozen_baseline_summary_sha256", "frozen_baseline_frames_sha256", "v1_summary_sha256", "exposure_audit_sha256"):
        c.require(a["plan"][key] == b["plan"][key], f"profile references differ: {key}")
    report = {"schema": "cube-points-alignment-profiles-comparison-v1", "status": "COMPATIBLE_COMPONENT_COMPARISON",
              "original_exposure": a["plan"]["original_exposure"], "original_reference_scope": a["plan"]["original_reference_scope"],
              "distill_minus_finetune": {selection: c.compare(args.roi_distill / selection, args.roi_finetune / selection) for selection in ("best", "best_points")},
              "class_and_video_metrics": {"roi_finetune": a["evaluations"], "roi_distill": b["evaluations"]},
              "facelet_acceptance": "NOT_EVALUATED", "notebook_latency_acceptance": "NOT_EVALUATED"}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    json_write(args.output, report)
    print(json.dumps({"status": report["status"], "output": str(args.output)}))
    return report


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("evaluate-profile")
    p.add_argument("--profile", choices=PROFILES, required=True)
    for name in ("best", "best-points", "manifest", "frozen-baseline", "v1-evaluation", "exposure-audit", "output"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--device", default="cpu")
    p.add_argument("--threads", type=int, choices=(1, 2, 4), default=2)
    p.add_argument("--review-only", action="store_true")
    q = sub.add_parser("compare-profiles")
    for name in ("roi-finetune", "roi-distill", "output"):
        q.add_argument("--" + name, type=Path, required=True)
    return parser.parse_args(argv)


if __name__ == "__main__":
    arguments = parse_args()
    if arguments.command == "evaluate-profile":
        evaluate_profile(arguments)
    else:
        compare_profiles(arguments)
