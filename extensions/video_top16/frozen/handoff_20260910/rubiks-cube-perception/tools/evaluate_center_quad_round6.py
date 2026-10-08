"""Frozen full-real412 evaluation of GT-free center-sticker quadrilateral fitting."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import platform
import sys
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import cv2
import numpy as np

from core.perception.center_quad_refine_round6 import CONFIG, refine_center_quads
from tools import evaluate_cube_cascade as e
from tools.evaluate_point_patch_refine import score, summarize


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_jsonl(path):
    return [json.loads(s) for s in Path(path).read_text(encoding="utf-8").splitlines() if s.strip()]


def protocol(args):
    sources = [Path(__file__), ROOT / "core/perception/center_quad_refine_round6.py",
               ROOT / "test/vision/test_center_quad_round6.py", ROOT / "tools/evaluate_cube_cascade.py",
               ROOT / "tools/evaluate_point_patch_refine.py"]
    return {"schema": "center-quad-original-pixel-round6-v1", "configuration": asdict(CONFIG),
            "confidence_strictly_greater_than": .25,
            "inputs": {name: {"path": str(getattr(args, name).resolve()), "sha256": sha(getattr(args, name))}
                       for name in ("cache", "manifest", "roi_cache")},
            "source_sha256": {str(p.relative_to(ROOT)): sha(p) for p in sources},
            "online_contract": "only decoded original BGR, frozen D_map candidate kind/xy_full/confidence/crop_id and frozen locator crop_id/xyxy/roi_xyxy/confidence; no GT mask, pose, physical identity, frame IDs, camera fiction or GT-based routing",
            "scale_contract": "max width/height of candidate's frozen predicted locator xyxy; region crop radius ceil(0.24*scale), clipped16..160px; no manual boxes",
            "geometric_contract": "connected fixed-color original-image region seeded by semantic center; four-side line fitting excluding rounded corners; up to2 whole-line alternatives per side and16 combinations; convexity/ambiguity fallback; diagonal intersection; no corner averaging",
            "coordinate_domain": "uncalibrated original pixel domain; lens distortion NOT corrected because real intrinsics unavailable",
            "candidate_contract": "retain every candidate count/order/kind/score; low confidence, work-cap overflow, missing support and ambiguity keep exact coordinates; max5px accepted displacement",
            "data_contract": "all412 unique frames; original encoded SHA verified on read; GT identical to frozen cache,2432 points in denominator; ROI coverage exact412",
            "cpu_threads": {"opencv": 1}, "warmup_calls": 10,
            "timing_scope": "complete incremental decoded BGR-to-refined-candidates call, including all crops/flood fill/line fitting/joint alternatives/adaptation; excludes image read/hash/decode, cached locator/keypoint/segmentation, pose and offline GT scoring",
            "p95_incremental_target_ms_strict": 10,
            "experiments": "one configuration frozen before real scoring; no threshold grid; later controls must be separately marked posthoc",
            "independent_blind_test": False, "facelet_acceptance": "NOT_EVALUATED_NO_INDEPENDENT_REAL_FACELET_GT",
            "deployment_changed": False}


def online_points(cached):
    # Explicit whitelist prevents manual fields leaking into online proposal or routing.
    return [{k: p[k] for k in ("kind", "xy_full", "confidence", "crop_id")}
            for p in cached["points"] if p["confidence"] > .25]


def online_rois(cached):
    return [{k: r[k] for k in ("crop_id", "xyxy", "roi_xyxy", "confidence")}
            for r in cached["predicted_rois"]]


def validate_inputs(records, cache, roi_cache):
    by_id = {r["sample_id"]: r for r in records}
    roi_by_id = {r["sample_id"]: r for r in roi_cache}
    if (len(records) != 412 or len(by_id) != 412 or len(cache) != 412
            or len({r["sample_id"] for r in cache}) != 412
            or len(roi_cache) != 412 or len(roi_by_id) != 412
            or {r["sample_id"] for r in cache} != set(by_id) or set(roi_by_id) != set(by_id)):
        raise ValueError("incomplete or duplicated real412 join")
    if sum(len(r["points"]) for r in records) != 2432:
        raise ValueError("manual GT denominator changed")
    for cached in cache:
        record = by_id[cached["sample_id"]]
        rois = roi_by_id[cached["sample_id"]]
        if cached["manual_points"] != record["points"]:
            raise ValueError("manual GT differs from original manifest")
        if cached["video_id"] != record["video_id"] or rois["video_id"] != record["video_id"]:
            raise ValueError("source video mismatch")
        roi_ids = {r["crop_id"] for r in rois["predicted_rois"]}
        if len(roi_ids) != len(rois["predicted_rois"]):
            raise ValueError("duplicate crop IDs")
        for point in cached["points"]:
            if point["crop_id"] not in roi_ids:
                raise ValueError("candidate has no frozen locator source")
        for roi in rois["predicted_rois"]:
            x1, y1, x2, y2 = roi["xyxy"]
            expected = [max(0, int(np.floor(x1 - .25 * (x2 - x1)))),
                        max(0, int(np.floor(y1 - .25 * (y2 - y1)))),
                        min(record["image_width"], int(np.ceil(x2 + .25 * (x2 - x1)))),
                        min(record["image_height"], int(np.ceil(y2 + .25 * (y2 - y1))))]
            if expected != roi["roi_xyxy"]:
                raise ValueError("frozen predicted crop expansion mismatch")
    return by_id, roi_by_id


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", type=Path, default=Path("artifacts/vision_cpu/cube_points_confidence_round4/D_map.jsonl"))
    p.add_argument("--manifest", type=Path, default=Path("external/evaluation_dev_full412/evaluation_manifest.jsonl"))
    p.add_argument("--roi-cache", type=Path, default=Path("artifacts/training/cube_points_roi_v3/completed/evaluations/cube_points_roi_v3/roi_distill/best/frames.jsonl"))
    p.add_argument("--output", type=Path, default=Path("artifacts/vision_cpu/center_quad_round6"))
    p.add_argument("--freeze-only", action="store_true")
    p.add_argument("--smoke", action="store_true", help="first3 frames functionality only; not formal benchmark")
    args = p.parse_args()
    records, cache, roi_cache = [read_jsonl(getattr(args, name)) for name in ("manifest", "cache", "roi_cache")]
    by_id, roi_by_id = validate_inputs(records, cache, roi_cache)
    plan = protocol(args)
    args.output.mkdir(parents=True, exist_ok=True)
    path = args.output / "protocol.json"
    if path.exists():
        if json.loads(path.read_text(encoding="utf-8")) != plan:
            raise ValueError("frozen protocol mismatch; no silent modification")
    elif args.freeze_only:
        e.write_json(path, plan)
    else:
        raise ValueError("freeze-only required before evaluating real frames")
    if args.freeze_only:
        print(json.dumps({"status": "FROZEN", "protocol_sha256": sha(path), "coverage": len(cache)}))
        return
    cv2.setNumThreads(1)
    selected = cache[:3] if args.smoke else cache
    dest = args.output / ("smoke3" if args.smoke else "full412")
    dest.mkdir(parents=True, exist_ok=False)
    baseline, refined_metrics, times, decode_times, shifts = [], [], [], [], []
    status_counts, transitions, combos = Counter(), Counter(), Counter()
    by_video = defaultdict(lambda: defaultdict(list))
    reader = e.ImageReader(args.manifest.parent)
    try:
        first = selected[0]
        first_image = reader.read(by_id[first["sample_id"]])
        for _ in range(plan["warmup_calls"]):
            refine_center_quads(first_image, online_points(first), online_rois(roi_by_id[first["sample_id"]]))
        with (dest / "frames.jsonl").open("w", encoding="utf-8") as stream:
            for index, cached in enumerate(selected):
                record = by_id[cached["sample_id"]]
                tick = perf_counter()
                image = reader.read(record)
                decode_times.append((perf_counter() - tick) * 1000)
                before = online_points(cached)
                rois = online_rois(roi_by_id[cached["sample_id"]])
                tick = perf_counter()
                after, audit = refine_center_quads(image, before, rois)
                elapsed_ms = (perf_counter() - tick) * 1000
                if len(after) != len(before):
                    raise ValueError("candidate count changed")
                for old, new in zip(before, after):
                    info = new["center_quad_refinement"]
                    if any(old[k] != new[k] for k in ("kind", "confidence", "crop_id")):
                        raise ValueError("detector semantics changed")
                    if not info["accepted"] and new["xy_full"] != old["xy_full"]:
                        raise ValueError("fallback moved coordinates")
                    if info["applied_shift_px"] > CONFIG.max_shift_px + 1e-8:
                        raise ValueError("shift cap violated")
                    combos[info.get("combinations_evaluated", 0)] += 1
                    if new["kind"] == "center":
                        shifts.append(info["applied_shift_px"])
                # Both independent GT scores run only after the online timer stopped.
                base_metric, base_good = score(record["points"], before)
                metric, good = score(record["points"], after)
                paired = {}
                for kind in e.KINDS:
                    for radius in (2, 5):
                        a, b = base_good[kind][radius], good[kind][radius]
                        for label, flags in (("improved", ~a & b), ("regressed", a & ~b)):
                            key = f"{kind}_{label}_at_{radius}px"
                            paired[key] = int(flags.sum())
                            transitions[key] += paired[key]
                baseline.append(base_metric)
                refined_metrics.append(metric)
                times.append(elapsed_ms)
                status_counts.update(audit["status_counts"])
                by_video[str(record["video_id"])]["baseline"].append(base_metric)
                by_video[str(record["video_id"])]["refined"].append(metric)
                stream.write(json.dumps({"sample_id": cached["sample_id"], "video_id": cached["video_id"],
                    "original_image_sha256": record["image"]["sha256"], "predicted_points": after,
                    "baseline_metrics": base_metric, "point_metrics": metric, "paired_threshold_changes": paired,
                    "incremental_ms": elapsed_ms, "audit": audit}, ensure_ascii=False, allow_nan=False) + "\n")
                if (index + 1) % 100 == 0:
                    print(json.dumps({"processed": index + 1}), flush=True)
    finally:
        reader.close()
    timing = e.percentiles(times)
    summary = {"status": "FUNCTIONALITY_SMOKE_NOT_BENCHMARK" if args.smoke else "FULL_REAL_DEVELOPMENT_CPU_EVALUATION",
        "frame_count": len(selected), "protocol_sha256": sha(path), "baseline": summarize(baseline),
        "refined": summarize(refined_metrics), "paired_GT_threshold_changes": dict(transitions),
        "status_counts": dict(status_counts), "applied_center_shift_px": e.percentiles(shifts),
        "joint_combinations_histogram": dict(combos), "incremental_ms": timing,
        "incremental_p95_strictly_below_10ms": None if args.smoke else timing["p95"] < 10,
        "frames_over_10ms": sum(t > 10 for t in times),
        "by_video": {video: {arm: summarize(rows) for arm, rows in arms.items()} for video, arms in by_video.items()},
        "read_hash_decode_ms": e.percentiles(decode_times), "timing_scope": plan["timing_scope"],
        "coordinate_domain": plan["coordinate_domain"], "facelet_acceptance": plan["facelet_acceptance"],
        "independent_blind_test": False, "deployment_changed": False,
        "runtime": {"python": sys.version, "opencv": cv2.__version__, "numpy": np.__version__,
                    "opencv_threads": cv2.getNumThreads(), "platform": platform.platform()}}
    e.write_json(dest / "summary.json", summary)
    e.write_json(dest / "artifact_manifest.json", {"protocol_sha256": sha(path),
        "files": {f.name: sha(f) for f in sorted(dest.iterdir()) if f.is_file()}})
    print(json.dumps({k: summary[k] for k in ("status", "frame_count", "incremental_ms", "paired_GT_threshold_changes", "status_counts")}))


if __name__ == "__main__":
    main()
