"""Evaluate frozen, GT-free original-image vertex refinements on CPU caches."""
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

from core.perception.point_patch_refine import PREREGISTERED_CONFIGS, refine_points
from tools import evaluate_cube_cascade as e


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_jsonl(path):
    return [json.loads(s) for s in Path(path).read_text(encoding="utf-8").splitlines() if s.strip()]


def score(manual, proposals):
    result, correctness = {}, {}
    for kind in e.KINDS:
        gt = np.asarray([p["xy_original_px"] for p in manual if p["kind"] == kind], float).reshape(-1, 2)
        pred = np.asarray([p["xy_full"] for p in proposals if p["kind"] == kind], float).reshape(-1, 2)
        result[kind] = e.match_points(gt, pred)
        distances = np.linalg.norm(gt[:, None] - pred[None, :], axis=2)
        correctness[kind] = {}
        for threshold in (2, 5):
            mask = np.zeros(len(gt), bool)
            for i, _ in e.gated_assignment(distances, distances <= threshold):
                mask[i] = True
            correctness[kind][threshold] = mask
    return result, correctness


def summarize(rows):
    out = {}
    keys = ("ground_truth_count", "prediction_count", "matched_count", "false_negative_count",
            "false_positive_count", "correct_at_2px", "correct_at_5px")
    for kind in (*e.KINDS, "combined"):
        values = [r[k] for r in rows for k in (e.KINDS if kind == "combined" else (kind,))]
        counts = {k: sum(r[k] for r in values) for k in keys}
        for t in (2, 5):
            counts[f"pck_at_{t}px"] = (counts[f"correct_at_{t}px"] / counts["ground_truth_count"]
                                       if counts["ground_truth_count"] else None)
        denom = counts["prediction_count"] + counts["ground_truth_count"]
        counts["f1_at_5px"] = 2 * counts["correct_at_5px"] / denom if denom else None
        counts["matched_epe_px"] = e.percentiles([m["distance_px"] for r in values for m in r["matches"]])
        out[kind] = counts
    return out


def make_plan(args, records, cache):
    sources = (Path(__file__), ROOT / "core/perception/point_patch_refine.py",
               ROOT / "test/vision/test_point_patch_refine.py", ROOT / "tools/evaluate_cube_cascade.py")
    return {"schema": "original-pixel-point-refinement-v1", "candidates": [asdict(c) for c in PREREGISTERED_CONFIGS],
            "baseline": {"source": str(args.cache.resolve()), "sha256": sha(args.cache),
                         "confidence_strictly_greater_than": .25, "model": "round3 D mAP CPU cache"},
            "manual_manifest": {"path": str(args.manifest.resolve()), "sha256": sha(args.manifest)},
            "frame_count": len(records), "cached_frame_count": len(cache),
            "source_hashes": {str(p.relative_to(ROOT)): sha(p) for p in sources},
            "online_contract": "original uint8 HD pixels; same variable-length proposals; only vertex coordinates; no GT, teacher or sample-ID routing",
            "timing_contract": "CPU one OpenCV thread; decoded-frame incremental refinement only; excludes cached point network, locator, segmentation, pose, scoring and file decode",
            "warmup_calls_per_candidate": 10, "candidate_order": "fixed cyclic rotation by frame index; every candidate runs on every frame",
            "independent_blind_test": False, "facelet_acceptance": "NOT_EVALUATED_NO_INDEPENDENT_GT",
            "selection_policy": "report every preregistered candidate; no automatic deployment or using development GT to select online corrections"}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", type=Path, default=Path("artifacts/vision_cpu/cube_points_confidence_round4/D_map.jsonl"))
    p.add_argument("--manifest", type=Path, default=Path("external/evaluation_dev_full412/evaluation_manifest.jsonl"))
    p.add_argument("--output", type=Path, default=Path("artifacts/vision_cpu/point_patch_refine_round5"))
    p.add_argument("--freeze-only", action="store_true")
    p.add_argument("--max-images", type=int)
    args = p.parse_args()
    if args.max_images is not None and not 1 <= args.max_images < 412:
        p.error("--max-images is only for a 1..411 image functionality smoke run")
    records, cache = read_jsonl(args.manifest), read_jsonl(args.cache)
    by_id = {r["sample_id"]: r for r in records}
    if len(records) != 412 or len(by_id) != 412 or len(cache) != 412 or {r["sample_id"] for r in cache} != set(by_id):
        raise ValueError("expected the exact complete real412 manifest/cache join")
    for row in cache:
        manual = by_id[row["sample_id"]]["points"]
        if manual != row["manual_points"]:
            raise ValueError("cached manual points differ from the frozen original annotation")
    plan = make_plan(args, records, cache)
    args.output.mkdir(parents=True, exist_ok=True)
    plan_path = args.output / "plan.json"
    if plan_path.exists():
        if json.loads(plan_path.read_text(encoding="utf-8")) != plan:
            raise ValueError("frozen plan mismatch; use a new output after reviewing any changes")
    else:
        if not args.freeze_only:
            raise ValueError("freeze candidate configurations with --freeze-only before evaluation")
        e.write_json(plan_path, plan)
    if args.freeze_only:
        print(json.dumps({"status": "PREREGISTERED", "plan_sha256": sha(plan_path), "candidates": len(PREREGISTERED_CONFIGS)}))
        return
    selected = cache if args.max_images is None else cache[:args.max_images]
    dest = args.output / ("full412" if args.max_images is None else f"smoke{args.max_images}")
    dest.mkdir(parents=True, exist_ok=False)
    cv2.setNumThreads(1)
    reader = e.ImageReader(args.manifest.parent)
    measurements = defaultdict(list)
    aggregate = defaultdict(list)
    status_counts = defaultdict(Counter)
    transitions = defaultdict(Counter)
    by_video = defaultdict(lambda: defaultdict(list))
    shifts = defaultdict(list)
    baseline_rows = []
    streams = {c.name: (dest / f"{c.name}.jsonl").open("w", encoding="utf-8") for c in PREREGISTERED_CONFIGS}
    try:
        first = reader.read(by_id[selected[0]["sample_id"]])
        first_points = [p for p in selected[0]["points"] if p["confidence"] > .25]
        for config in PREREGISTERED_CONFIGS:
            for _ in range(plan["warmup_calls_per_candidate"]):
                refine_points(first, first_points, config)
        for index, cached in enumerate(selected):
            record = by_id[cached["sample_id"]]
            start = perf_counter()
            frame = reader.read(record)
            measurements["read_hash_decode"].append((perf_counter() - start) * 1000)
            points = [p for p in cached["points"] if p["confidence"] > .25]
            base_metrics, base_good = score(record["points"], points)
            baseline_rows.append(base_metrics)
            by_video["baseline"][str(record["video_id"])].append(base_metrics)
            shift = index % len(PREREGISTERED_CONFIGS)
            order = PREREGISTERED_CONFIGS[shift:] + PREREGISTERED_CONFIGS[:shift]
            for config in order:
                start = perf_counter()
                refined, audit = refine_points(frame, points, config)
                elapsed_ms = (perf_counter() - start) * 1000
                metrics, good = score(record["points"], refined)
                paired = {}
                for kind in e.KINDS:
                    for threshold in (2, 5):
                        before, after = base_good[kind][threshold], good[kind][threshold]
                        for name, flags in (("improved", ~before & after), ("regressed", before & ~after)):
                            key = f"{kind}_{name}_at_{threshold}px"
                            paired[key] = int(flags.sum())
                            transitions[config.name][key] += paired[key]
                measurements[config.name].append(elapsed_ms)
                aggregate[config.name].append(metrics)
                by_video[config.name][str(record["video_id"])].append(metrics)
                status_counts[config.name].update(audit["status_counts"])
                shifts[config.name].extend(p["patch_refinement"]["applied_shift_px"] for p in refined if p["kind"] == "vertex")
                row = {"sample_id": record["sample_id"], "video_id": record["video_id"], "predicted_points": refined,
                       "point_metrics": metrics, "paired_threshold_changes": paired,
                       "incremental_refinement_ms": elapsed_ms, "audit": audit, "facelet_acceptance": "NOT_EVALUATED"}
                streams[config.name].write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
            if (index + 1) % 100 == 0:
                print(json.dumps({"processed": index + 1}), flush=True)
    finally:
        reader.close()
        for stream in streams.values():
            stream.close()
    report = {"status": "FULL_DEVELOPMENT_CPU_EVALUATION" if args.max_images is None else "FUNCTIONALITY_SMOKE_NOT_BENCHMARK",
              "frame_count": len(selected), "plan_sha256": sha(plan_path), "baseline": summarize(baseline_rows),
              "candidates": {c.name: {"configuration": asdict(c), "metrics": summarize(aggregate[c.name]),
                                       "paired_GT_threshold_changes": dict(transitions[c.name]),
                                       "refinement_status_counts": dict(status_counts[c.name]),
                                       "applied_vertex_shift_px": e.percentiles(shifts[c.name]),
                                       "incremental_refinement_ms": e.percentiles(measurements[c.name])}
                             for c in PREREGISTERED_CONFIGS},
              "by_video": {name: {video: summarize(rows) for video, rows in videos.items()} for name, videos in by_video.items()},
              "read_hash_decode_ms": e.percentiles(measurements["read_hash_decode"]),
              "timing_scope": plan["timing_contract"], "opencv_threads": cv2.getNumThreads(),
              "runtime": {"python": sys.version, "opencv": cv2.__version__, "numpy": np.__version__, "platform": platform.platform()},
              "facelet_acceptance": plan["facelet_acceptance"], "independent_blind_test": False,
              "deployment_changed": False}
    e.write_json(dest / "summary.json", report)
    e.write_json(dest / "artifact_manifest.json", {"plan_sha256": sha(plan_path), "files": {p.name: sha(p) for p in sorted(dest.iterdir()) if p.is_file()}})
    print(json.dumps({"status": report["status"], "frames": len(selected),
                      "baseline": report["baseline"]["combined"],
                      "candidates": {k: {"metrics": v["metrics"]["combined"], "incremental_refinement_ms": v["incremental_refinement_ms"],
                                          "changes": v["paired_GT_threshold_changes"]} for k, v in report["candidates"].items()}}), flush=True)


if __name__ == "__main__":
    main()
