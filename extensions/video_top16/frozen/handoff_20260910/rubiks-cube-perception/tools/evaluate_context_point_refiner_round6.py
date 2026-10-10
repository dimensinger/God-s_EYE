"""Independent real412 evaluation and held-out known-shift context diagnostics.

GT never controls a crop, a correction, or which candidate receives a known
shift. Frozen original-GT matches are only an offline reporting cohort.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
import math
from pathlib import Path
import sys
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
from tools import evaluate_cube_cascade as e
from tools.evaluate_point_patch_refine import score, summarize

CONFIDENCES = (.25, .05)
KNOWN_SHIFTS = ((4., 0.), (-4., 0.), (0., 4.), (0., -4.),
                (8., 0.), (-8., 0.), (0., 8.), (0., -8.))
SHIFT_IMAGE_MARGIN = 8.
SHIFT_PER_VIDEO = 32
SHIFT_SELECTION_SEED = "context-known-shift-round6-20260912"


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_jsonl(path):
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


def select_shift_rows(cache, *, per_video=SHIFT_PER_VIDEO):
    """Select without GT, image content, model score, or observed error."""
    grouped = defaultdict(list)
    ids = set()
    for row in cache:
        if row["sample_id"] in ids or row.get("video_id") in (None, ""):
            raise ValueError("unique sample identities and video groups are required")
        ids.add(row["sample_id"])
        grouped[str(row["video_id"])].append(row)
    if len(grouped) != 3 or any(len(rows) < per_video for rows in grouped.values()):
        raise ValueError("shift diagnosis requires three development videos with the frozen per-video count")
    selected = []
    for video in sorted(grouped):
        ordered = sorted(grouped[video], key=lambda r: (
            hashlib.sha256(f"{SHIFT_SELECTION_SEED}|{r['sample_id']}".encode()).hexdigest(), str(r["sample_id"])))
        selected.extend(ordered[:per_video])
    return selected


def shift_candidates(points, image_size, delta):
    """Exactly shift eligible detector coordinates; retain count/ROI association.

    Eligibility is the same for all eight interventions: original candidate
    coordinates must lie at least 8px inside the image. No GT is accepted here.
    """
    width, height = image_size
    if width < 1 or height < 1 or tuple(map(float, delta)) not in KNOWN_SHIFTS:
        raise ValueError("invalid original image dimensions or unfrozen shift")
    displaced, eligibility = [], []
    for point in points:
        xy = np.asarray(point["xy_full"], dtype=float)
        if xy.shape != (2,) or not np.isfinite(xy).all():
            raise ValueError("finite original detector coordinates are required")
        eligible = (SHIFT_IMAGE_MARGIN <= xy[0] <= width - 1 - SHIFT_IMAGE_MARGIN
                    and SHIFT_IMAGE_MARGIN <= xy[1] <= height - 1 - SHIFT_IMAGE_MARGIN)
        displaced.append({**point, "xy_full": (xy + delta if eligible else xy).tolist()})
        eligibility.append(bool(eligible))
    return displaced, eligibility


def response_values(original, base_corrected, shifted, shifted_corrected, eligible, delta, indices=None):
    """Return actual decoder compensation; ideal=1, zero-offset response=0."""
    lengths = {len(original), len(base_corrected), len(shifted), len(shifted_corrected), len(eligible)}
    if len(lengths) != 1:
        raise ValueError("known-shift comparison requires retained candidate ordering/count")
    displacement = np.asarray(delta, float)
    squared_norm = float(displacement @ displacement)
    if tuple(displacement) not in KNOWN_SHIFTS:
        raise ValueError("unknown shift")
    allowed = set(range(len(original))) if indices is None else set(indices)
    values = []
    for index in sorted(allowed):
        if not eligible[index]:
            continue
        c, q, moved, q_moved = (np.asarray(points[index]["xy_full"], float)
                                 for points in (original, base_corrected, shifted, shifted_corrected))
        if not all(v.shape == (2,) and np.isfinite(v).all() for v in (c, q, moved, q_moved)):
            raise ValueError("nonfinite known-shift result")
        if not np.allclose(moved - c, displacement, atol=1e-10, rtol=0):
            raise ValueError("known displacement was clipped or changed")
        offset_response = (q_moved - moved) - (q - c)
        values.append({"candidate_index": index, "kind": original[index]["kind"],
                       "compensation_ratio": -float(offset_response @ displacement) / squared_norm,
                       "residual_output_drift_px": float(np.linalg.norm(q_moved - q)),
                       "offset_response_xy": offset_response.tolist()})
    return values


def summarize_response(values):
    return {"count": len(values),
            "compensation_ratio": e.percentiles([v["compensation_ratio"] for v in values]),
            "residual_output_drift_px": e.percentiles([v["residual_output_drift_px"] for v in values]),
            "interpretation": "ideal compensation1/output drift0; unchanged zero offsets imply compensation0/output drift equal known shift; consistency alone is not GT accuracy"}


def freeze_original_gt_pairs(manual, original_points):
    """Offline one-to-one original matching, never fed into inference/eligibility."""
    pairs = []
    for kind in e.KINDS:
        gt_indices = [i for i, p in enumerate(manual) if p["kind"] == kind]
        prediction_indices = [i for i, p in enumerate(original_points) if p["kind"] == kind]
        gt = np.asarray([manual[i]["xy_original_px"] for i in gt_indices], float).reshape(-1, 2)
        pred = np.asarray([original_points[i]["xy_full"] for i in prediction_indices], float).reshape(-1, 2)
        distances = np.linalg.norm(gt[:, None] - pred[None, :], axis=2)
        for i, j in e.gated_assignment(distances, distances <= 20.):
            pairs.append({"candidate_index": prediction_indices[j], "gt_index": gt_indices[i],
                          "kind": kind, "gt_xy": gt[i].tolist(), "original_error_px": float(distances[i, j]),
                          "cohort": "original_match_le5px" if distances[i, j] <= 5. else "original_match_5to20px"})
    return pairs


def fixed_match_errors(pairs, original, base_corrected, shifted, shifted_corrected, eligibility):
    errors = []
    for pair in pairs:
        index = pair["candidate_index"]
        if not eligibility[index]:
            continue
        target = np.asarray(pair["gt_xy"], float)
        row = {"candidate_index": index, "gt_index": pair["gt_index"], "kind": pair["kind"], "cohort": pair["cohort"]}
        for name, points in (("original_detector", original), ("unshifted_refined", base_corrected),
                             ("shifted_without_refinement", shifted), ("shifted_refined", shifted_corrected)):
            row[name] = float(np.linalg.norm(np.asarray(points[index]["xy_full"], float) - target))
        errors.append(row)
    return errors


def summarize_fixed_errors(rows):
    result = {"matched_candidate_count": len(rows), "scope": "only frozen original20px one-to-one matches and geometry-eligible candidates; conditional subset, not full GT recall"}
    for name in ("original_detector", "unshifted_refined", "shifted_without_refinement", "shifted_refined"):
        errors = [row[name] for row in rows]
        result[name] = {"epe_px": e.percentiles(errors),
                        "fraction_within_2px": sum(v <= 2 for v in errors) / len(errors) if errors else None,
                        "fraction_within_5px": sum(v <= 5 for v in errors) / len(errors) if errors else None}
    return result


def paired_gt_changes(before_good, after_good):
    changes = {}
    for kind in e.KINDS:
        for radius in (2, 5):
            before, after = before_good[kind][radius], after_good[kind][radius]
            changes[f"{kind}_improved_at_{radius}px"] = int((~before & after).sum())
            changes[f"{kind}_originally_correct_regressed_at_{radius}px"] = int((before & ~after).sum())
    return changes


def failure_tails(metrics):
    """All-GT failure counts accompany conditional matched EPE percentiles."""
    result = {}
    for kind in e.KINDS:
        value = metrics[kind]
        result[kind] = {"GT_not_within5": value["ground_truth_count"] - value["correct_at_5px"],
                        "matched5to20_count": value["matched_count"] - value["correct_at_5px"],
                        "unmatched_at20_count": value["false_negative_count"]}
    return result


def run_context(model, image_bgr, candidates, rois, *, infer=None):
    """GT-free timed caller, including RGB and canonical candidate adaptation."""
    import cv2
    if infer is None:
        from training.context_point_refiner_round6.inference import refine_candidates
        infer = refine_candidates
    started = perf_counter()
    rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    inputs = [{**{k: v for k, v in point.items() if k != "xy_full"},
               "x": point["xy_full"][0], "y": point["xy_full"][1]} for point in candidates]
    adapted = perf_counter()
    result = infer(model, rgb, inputs, rois, batch_size=16, min_probability=.5)
    if result["candidate_count"] != len(candidates) or len(result["candidates"]) != len(candidates):
        raise ValueError("context module changed candidate count")
    updated = []
    for old, new in zip(candidates, result["candidates"]):
        if any(new[key] != old[key] for key in ("kind", "confidence", "crop_id")):
            raise ValueError("context module changed candidate order, class, confidence or ROI")
        trace = new["context_refinement"]
        xy = [new["x"], new["y"]]
        if not trace["accepted"] and xy != old["xy_full"]:
            raise ValueError("rejected correction failed exact coordinate fallback")
        if not np.isfinite(xy).all():
            raise ValueError("nonfinite online coordinate")
        updated.append({**old, "xy_full": xy, "context_refinement": trace})
    finished = perf_counter()
    timing = {**result["timing_ms"], "rgb_input_adaptation": (adapted - started) * 1000,
              "complete_module": (finished - started) * 1000}
    return updated, timing, {"accepted_corrections": result["refined_count"],
                             "retained_candidates": len(updated), "contexts_encoded": result["context_count"]}


def raw_response_values(base_corrected, shifted_corrected, eligibility, delta):
    """Ungated network response is diagnostic only, alongside actual outputs."""
    vector = np.asarray(delta, float)
    norm2 = float(vector @ vector)
    rows = []
    for i, (original, shifted) in enumerate(zip(base_corrected, shifted_corrected)):
        if not eligibility[i]:
            continue
        first, second = original["context_refinement"], shifted["context_refinement"]
        if "predicted_offset_xy" not in first or "predicted_offset_xy" not in second:
            continue
        a, b = np.asarray(first["predicted_offset_xy"]), np.asarray(second["predicted_offset_xy"])
        rows.append({"candidate_index": i, "kind": original["kind"],
                     "compensation_ratio": -float((b - a) @ vector) / norm2,
                     "residual_output_drift_px": float(np.linalg.norm(vector + b - a))})
    return rows


def make_protocol(args, cache):
    chosen = select_shift_rows(cache)
    return {"schema": "context-point-round6-independent-evaluation-v1",
            "confidence_strictly_greater_than": list(CONFIDENCES), "validity_min_probability": .5,
            "cpu_backend": "OpenVINO_FP32_shared_Torch_moment_decoder", "threads": 4, "batch_size": 16,
            "candidate_policy": "retain every candidate/class/confidence/ROI association; rejected correction restores original coordinate; process overflow without truncation",
            "context_policy": "encode each referenced original detector ROI once per frame call; no cross-frame context cache; known shifts never change ROI",
            "timing_scope": "decoded BGR original to RGB, shared context crops/encoder, all local patches/batches, shared heatmap decode and candidate adaptation; excludes cached detector/locator/segmentation/pose and all fileIO/GT scoring",
            "module_speed_gate": {"full_frame_p95_strictly_less_than_ms": 10., "scope": "complete_module"},
            "warmup_calls": 10, "full_evaluation_frames": 412, "full_GT_denominator": 2432,
            "known_shifts": [list(delta) for delta in KNOWN_SHIFTS], "shift_image_margin_px": SHIFT_IMAGE_MARGIN,
            "shift_eligibility": "original detector coordinate at least8px inside image, identical eligibility for all8 interventions; no GT qualification",
            "shift_selection": {"seed": SHIFT_SELECTION_SEED, "per_video": SHIFT_PER_VIDEO,
                                "sample_ids": [row["sample_id"] for row in chosen],
                                "videos": dict(Counter(str(row["video_id"]) for row in chosen))},
            "shift_reporting": "actual applied compensation, ungated network compensation, residual output drift; full candidates versus frozen original20px one-to-one GT-match cohorts (<=5 and5..20) separately; no post-shift rematching within frozen cohorts",
            "shift_interpretation": "compensation1 and drift0 are ideal invariance, compensation0 means no offset response; invariance alone cannot establish GT accuracy",
            "inputs": {name: {"path": str(path.resolve()), "sha256": sha(path)} for name, path in (
                ("point_cache", args.cache), ("original_manifest", args.manifest),
                ("predicted_ROIs", args.rois), ("training_data_summary", args.data_summary))},
            "independent_blind_test": False, "facelet_acceptance": "NOT_EVALUATED_NO_INDEPENDENT_FACELET_GT",
            "deployment_changed": False}


def verify_inputs(args):
    cache, records_list, roi_rows = read_jsonl(args.cache), read_jsonl(args.manifest), read_jsonl(args.rois)
    records = {row["sample_id"]: row for row in records_list}
    roi_map = {row["sample_id"]: {str(roi["crop_id"]): roi["roi_xyxy"] for roi in row["predicted_rois"]} for row in roi_rows}
    if (len(cache) != 412 or len(records_list) != 412 or len(records) != 412 or len(roi_rows) != 412
            or len(roi_map) != 412 or {r["sample_id"] for r in cache} != set(records) or set(roi_map) != set(records)
            or sum(len(r["points"]) for r in records_list) != 2432):
        raise ValueError("complete real412/2432GT inputs required")
    for row in cache:
        if row["manual_points"] != records[row["sample_id"]]["points"]:
            raise ValueError("cached GT differs from original manual manifest")
        if any(str(point["crop_id"]) not in roi_map[row["sample_id"]] for point in row["points"]):
            raise ValueError("point has no immutable source ROI")
    return cache, records, roi_map


def run_full(args, model, dest, cache, records, rois, bindings):
    metrics_before, metrics_after = defaultdict(list), defaultdict(list)
    changes, tails_before, tails_after = defaultdict(Counter), defaultdict(Counter), defaultdict(Counter)
    timings, by_video, call_counts = defaultdict(list), defaultdict(lambda: defaultdict(list)), defaultdict(Counter)
    io_times = []
    streams = {confidence: (dest / f"conf{int(confidence * 100):02d}.jsonl").open("w", encoding="utf8") for confidence in CONFIDENCES}
    reader = e.ImageReader(args.manifest.parent)
    selected = cache[:3] if args.random_smoke else cache
    try:
        first = selected[0]
        image = reader.read(records[first["sample_id"]])
        initial = [p for p in first["points"] if p["confidence"] > .05]
        for _ in range(2 if args.random_smoke else 10):
            run_context(model, image, initial, rois[first["sample_id"]])
        for index, row in enumerate(selected):
            record = records[row["sample_id"]]
            tick = perf_counter(); image = reader.read(record); io_times.append((perf_counter() - tick) * 1000)
            order = CONFIDENCES[index % 2:] + CONFIDENCES[:index % 2]
            for confidence in order:
                before = [p for p in row["points"] if p["confidence"] > confidence]
                after, timing, audit = run_context(model, image, before, rois[row["sample_id"]])
                before_metrics, before_good = score(record["points"], before)
                after_metrics, after_good = score(record["points"], after)
                paired = paired_gt_changes(before_good, after_good)
                original_tail, refined_tail = failure_tails(before_metrics), failure_tails(after_metrics)
                metrics_before[confidence].append(before_metrics); metrics_after[confidence].append(after_metrics)
                timings[confidence].append(timing); changes[confidence].update(paired); call_counts[confidence].update(audit)
                for kind in e.KINDS:
                    tails_before[confidence].update({f"{kind}/{k}": v for k, v in original_tail[kind].items()})
                    tails_after[confidence].update({f"{kind}/{k}": v for k, v in refined_tail[kind].items()})
                by_video[f"conf{int(confidence * 100):02d}/baseline"][str(row["video_id"])].append(before_metrics)
                by_video[f"conf{int(confidence * 100):02d}/context"][str(row["video_id"])].append(after_metrics)
                streams[confidence].write(json.dumps({"sample_id": row["sample_id"], "video_id": row["video_id"],
                    "baseline_points": before, "predicted_points": after, "baseline_metrics": before_metrics,
                    "point_metrics": after_metrics, "paired_GT_changes": paired, "original_failure_tails": original_tail,
                    "refined_failure_tails": refined_tail, "timing_ms": timing, "audit": audit}, allow_nan=False) + "\n")
            if (index + 1) % 100 == 0:
                print(json.dumps({"phase": "full", "processed": index + 1}), flush=True)
    finally:
        reader.close()
        for stream in streams.values(): stream.close()
    branches = {}
    for confidence in CONFIDENCES:
        timing = {key: e.percentiles([v[key] for v in timings[confidence]]) for key in timings[confidence][0]}
        branches[f"conf{int(confidence * 100):02d}"] = {"baseline": summarize(metrics_before[confidence]),
            "context": summarize(metrics_after[confidence]), "paired_GT_changes": dict(changes[confidence]),
            "original_failure_tails": dict(tails_before[confidence]), "refined_failure_tails": dict(tails_after[confidence]),
            "timing_ms": timing, "calls": dict(call_counts[confidence]),
            "complete_module_p95_lt10ms": None if args.random_smoke else timing["complete_module"]["p95"] < 10.}
    return {"status": "RANDOM_FUNCTIONALITY_NOT_ACCURACY_NOT_BENCHMARK" if args.random_smoke else "FULL412_TRAINED_CONTEXT_CPU_EVALUATION",
            "frames": len(selected), "bindings": bindings, "branches": branches,
            "by_video": {name: {video: summarize(items) for video, items in videos.items()} for name, videos in by_video.items()},
            "read_hash_decode_ms": e.percentiles(io_times), "full_GT_denominator": 2432 if not args.random_smoke else None,
            "independent_blind_test": False, "facelet_acceptance": "NOT_EVALUATED", "deployment_changed": False}


def run_shifts(args, model, dest, cache, records, rois, bindings):
    selected = select_shift_rows(cache)
    if args.random_smoke: selected = selected[:3]
    measurements, all_responses, raw_responses, cohort_responses, fixed_errors = (defaultdict(list) for _ in range(5))
    all_gt, shifted_baseline_gt, original_gt, unshifted_gt = (defaultdict(list) for _ in range(4))
    counts = defaultdict(Counter)
    stream = (dest / "frames.jsonl").open("w", encoding="utf8")
    reader = e.ImageReader(args.manifest.parent)
    try:
        first = selected[0]; image = reader.read(records[first["sample_id"]])
        initial = [p for p in first["points"] if p["confidence"] > .05]
        for _ in range(2 if args.random_smoke else 10): run_context(model, image, initial, rois[first["sample_id"]])
        for row_index, row in enumerate(selected):
            record = records[row["sample_id"]]; image = reader.read(record)
            for confidence in CONFIDENCES:
                before = [p for p in row["points"] if p["confidence"] > confidence]
                base_corrected, _, _ = run_context(model, image, before, rois[row["sample_id"]])
                original_gt[confidence].append(score(record["points"], before)[0])
                unshifted_gt[confidence].append(score(record["points"], base_corrected)[0])
                pairs = freeze_original_gt_pairs(record["points"], before)
                for delta in KNOWN_SHIFTS:
                    key = f"conf{int(confidence * 100):02d}/dx{delta[0]:g}_dy{delta[1]:g}"
                    shifted, eligibility = shift_candidates(before, (record["image_width"], record["image_height"]), delta)
                    corrected, timing, audit = run_context(model, image, shifted, rois[row["sample_id"]])
                    actual = response_values(before, base_corrected, shifted, corrected, eligibility, delta)
                    raw = raw_response_values(base_corrected, corrected, eligibility, delta)
                    fixed = fixed_match_errors(pairs, before, base_corrected, shifted, corrected, eligibility)
                    count = {"frames": 1, "original_candidates": len(before), "shifted_candidates": sum(eligibility),
                             "skipped_border_candidates": len(before) - sum(eligibility),
                             "eligible_original20px_matches": len(fixed), "accepted_corrections": audit["accepted_corrections"]}
                    counts[key].update(count); measurements[key].append(timing); all_responses[key].extend(actual); raw_responses[key].extend(raw)
                    fixed_errors[key].extend(fixed)
                    for cohort in ("original_match_le5px", "original_match_5to20px"):
                        indices = [pair["candidate_index"] for pair in pairs if pair["cohort"] == cohort]
                        cohort_responses[key + "/" + cohort].extend(response_values(before, base_corrected, shifted, corrected, eligibility, delta, indices))
                    gt_metrics = score(record["points"], corrected)[0]
                    shifted_metrics = score(record["points"], shifted)[0]
                    all_gt[key].append(gt_metrics); shifted_baseline_gt[key].append(shifted_metrics)
                    stream.write(json.dumps({"sample_id": row["sample_id"], "video_id": row["video_id"], "confidence": confidence,
                        "known_shift": list(delta), "eligibility": eligibility, "counts": count,
                        "shifted_input_candidates": shifted, "corrected_candidates": corrected,
                        "actual_response": actual, "raw_network_response": raw, "frozen_match_errors": fixed,
                        "point_metrics_all_GT": gt_metrics, "shifted_baseline_metrics_all_GT": shifted_metrics,
                        "timing_ms": timing, "ROI_policy": "same immutable original candidate crop_id"}, allow_nan=False) + "\n")
            if (row_index + 1) % 24 == 0:
                print(json.dumps({"phase": "known_shifts", "processed": row_index + 1}), flush=True)
    finally:
        reader.close(); stream.close()
    branches = {}
    for key in sorted(counts):
        branches[key] = {"coverage": dict(counts[key]), "all_eligible_candidate_actual_response": summarize_response(all_responses[key]),
            "all_eligible_candidate_raw_response_diagnostic": summarize_response(raw_responses[key]),
            "frozen_original_GT_cohorts": {cohort: {
                "response": summarize_response(cohort_responses[key + "/" + cohort]),
                "fixed_correspondence_errors": summarize_fixed_errors([r for r in fixed_errors[key] if r["cohort"] == cohort])}
                for cohort in ("original_match_le5px", "original_match_5to20px")},
            "all_GT_shifted_without_refinement": summarize(shifted_baseline_gt[key]), "all_GT_shifted_refined": summarize(all_gt[key]),
            "timing_ms": {k: e.percentiles([v[k] for v in measurements[key]]) for k in measurements[key][0]}}
    return {"status": "RANDOM_KNOWN_SHIFT_FUNCTIONALITY_NOT_ACCURACY" if args.random_smoke else "FIXED96_KNOWN_SHIFT_TRAINED_DIAGNOSTIC",
            "frames": len(selected), "sample_ids": [r["sample_id"] for r in selected], "bindings": bindings, "branches": branches,
            "unshifted_baseline": {str(c): summarize(v) for c, v in original_gt.items()},
            "unshifted_context": {str(c): summarize(v) for c, v in unshifted_gt.items()},
            "scope": "fixed96 development intervention, not the full412 acceptance; GT never chooses perturbations or crops; fixed-match subset and all-candidate consistency reported separately",
            "independent_blind_test": False, "facelet_acceptance": "NOT_EVALUATED", "deployment_changed": False}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=Path("artifacts/training/context_point_refiner_round6/completed/best.pt"))
    parser.add_argument("--cache", type=Path, default=Path("artifacts/vision_cpu/cube_points_confidence_round4/D_map.jsonl"))
    parser.add_argument("--manifest", type=Path, default=Path("external/evaluation_dev_full412/evaluation_manifest.jsonl"))
    parser.add_argument("--rois", type=Path, default=Path("artifacts/vision_cpu/cube_points_confidence_round4_candidate/frames.jsonl"))
    parser.add_argument("--data-summary", type=Path, default=Path("artifacts/training/context_point_refiner_round6/data_audit/summary.json"))
    parser.add_argument("--output", type=Path, default=Path("artifacts/vision_cpu/context_point_refiner_round6"))
    parser.add_argument("--phase", choices=("full", "shifts"), default="full")
    parser.add_argument("--freeze-only", action="store_true")
    parser.add_argument("--random-smoke", action="store_true")
    args = parser.parse_args()
    cache, records, rois = verify_inputs(args)
    protocol = make_protocol(args, cache)
    args.output.mkdir(parents=True, exist_ok=True)
    protocol_path = args.output / "protocol.json"
    if protocol_path.exists():
        if json.loads(protocol_path.read_text(encoding="utf8")) != protocol: raise ValueError("frozen protocol mismatch")
    elif args.freeze_only:
        e.write_json(protocol_path, protocol)
    else: raise ValueError("run --freeze-only before executing the preregistered experiment")
    if args.freeze_only:
        print(json.dumps({"status": "PREREGISTERED", "protocol_sha256": sha(protocol_path), "shift_frames": 96})); return
    import cv2, torch
    from training.context_point_refiner_round6.model import ContextPointRefiner, fuse_for_cpu
    from training.context_point_refiner_round6.openvino import build_openvino_refiner, load_openvino_context_refiner, check_output_parity
    torch.set_num_threads(4); torch.set_num_interop_threads(1); cv2.setNumThreads(1); torch.manual_seed(20260912)
    name = ("random_" + args.phase + "3") if args.random_smoke else ("full412" if args.phase == "full" else "known_shifts96")
    dest = args.output / name; dest.mkdir(parents=True, exist_ok=False)
    if args.random_smoke:
        model = build_openvino_refiner(fuse_for_cpu(ContextPointRefiner().eval()), dest / "openvino", threads=4)
        checkpoint = None
    else:
        saved = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
        data = json.loads(args.data_summary.read_text(encoding="utf8"))
        if int(saved.get("epoch", 0)) < 1 or saved.get("manifest_sha256") != data["manifest_sha256"]:
            raise ValueError("checkpoint lacks a trained epoch bound to audited real data")
        model = load_openvino_context_refiner(args.checkpoint, dest / "openvino", threads=4)
        checkpoint = {"path": str(args.checkpoint.resolve()), "sha256": sha(args.checkpoint), "epoch": saved["epoch"],
                      "training_manifest_sha256": saved["manifest_sha256"],
                      "conditional_training_pck5_floor_pass": saved["metrics"].get("pck5_floor_pass"),
                      "deployment_qualified": False}
    parity = check_output_parity(model.torch_model, model)
    e.write_json(dest / "backend_parity.json", parity)
    sources = [Path(__file__), ROOT / "test/vision/test_context_point_eval_round6.py", ROOT / "tools/evaluate_point_patch_refine.py",
               ROOT / "tools/evaluate_cube_cascade.py", *sorted((ROOT / "training/context_point_refiner_round6").glob("*.py"))]
    bindings = {"protocol_sha256": sha(protocol_path), "checkpoint": checkpoint,
                "code_sha256": {str(p.relative_to(ROOT)): sha(p) for p in sources},
                "backend_export": model.export_manifest, "backend_parity": parity, "model": model.specification(),
                "trained_weights_used": not args.random_smoke, "torch_version": str(torch.__version__), "opencv_version": cv2.__version__}
    e.write_json(dest / "run_bindings.json", bindings)
    report = (run_full if args.phase == "full" else run_shifts)(args, model, dest, cache, records, rois, bindings)
    e.write_json(dest / "summary.json", report)
    e.write_json(dest / "artifact_manifest.json", {"protocol_sha256": sha(protocol_path),
                 "files": {str(p.relative_to(dest)): sha(p) for p in sorted(dest.rglob("*")) if p.is_file()}})
    if args.phase == "full":
        brief = {k: {"baseline": v["baseline"]["combined"], "context": v["context"]["combined"],
                      "paired": v["paired_GT_changes"], "module_ms": v["timing_ms"]["complete_module"],
                      "p95_lt10ms": v["complete_module_p95_lt10ms"]} for k, v in report["branches"].items()}
    else:
        brief = {k: {"actual_compensation": v["all_eligible_candidate_actual_response"],
                      "raw_compensation": v["all_eligible_candidate_raw_response_diagnostic"],
                      "coverage": v["coverage"]} for k, v in report["branches"].items()}
    print(json.dumps({"status": report["status"], "frames": report["frames"], "branches": brief}, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
