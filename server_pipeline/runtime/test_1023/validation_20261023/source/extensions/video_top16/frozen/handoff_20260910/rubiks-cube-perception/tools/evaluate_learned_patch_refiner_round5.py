"""Full real412 CPU evaluation of learned original-pixel point refinement.

Every detector candidate is retained, including rejected refinements and all
extra points. GT participates only in scoring after the online call completes.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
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
import torch

from training.point_patch_refiner.inference import load_refiner, refine_candidates
from training.point_patch_refiner.model import PointPatchRefiner
from training.point_patch_refiner.patches import CROP_CONTRACT, extract_patch_rgb, patch_to_chw
from tools import evaluate_cube_cascade as e
from tools.evaluate_point_patch_refine import score, summarize

THRESHOLDS = (.25, .05)
GATES = (("valid_gate", .5), ("offset_only", None))


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_jsonl(path):
    return [json.loads(s) for s in Path(path).read_text(encoding="utf-8").splitlines() if s.strip()]


def arm_name(confidence, gate):
    return f"conf{int(round(confidence * 100)):02d}_{gate}"


def protocol(args):
    return {"schema": "learned-original-patch-round5-evaluation-v1",
            "detector_candidate_thresholds_strict": list(THRESHOLDS),
            "refinement_gates": dict(GATES), "cpu_threads": 4, "opencv_threads": 1,
            "network_backend": "pytorch_cpu_fp32_batchnorm_fused", "batch_size": 16,
            "overflow_policy": "continue in batches; pad final batch to16; never truncate candidates",
            "warmup_calls": 10, "seed_random_functionality": 20260912,
            "original_crop_contract": CROP_CONTRACT,
            "checkpoint_path": str(args.checkpoint.resolve()),
            "inputs": {"cache_path": str(args.cache.resolve()), "cache_sha256": sha(args.cache),
                       "manifest_path": str(args.manifest.resolve()), "manifest_sha256": sha(args.manifest)},
            "data_contract": "all412 original SHA-verified frames; manual_points exactly equal manifest; all2432 GT in denominator",
            "online_contract": "same candidate ordering/count/kind/detector confidence; validity only gates offset; rejection restores original coordinates; no GT routing",
            "timing_scope": "decoded BGR original image to RGB, all48px original-pixel crops, tensor packing, all padded batch16 networks, bounded decode and result adaptation; excludes fileIO and GT scoring; excludes cached detector, locator, seg and pose",
            "execution_order": "all4 preregistered arms every frame; cyclic rotation by frame index",
            "selection": "report every arm; no automatic model deployment or GT-dependent online choice",
            "independent_blind_test": False, "facelet_acceptance": "NOT_EVALUATED_NO_INDEPENDENT_FACELET_GT"}


def check_actual_remote_crop(args, records):
    """One true remote training PNG, not a synthetic local roundtrip."""
    metadata = json.loads(args.parity_row.read_text(encoding="utf-8"))
    row = records[metadata["source_sample_id"]]
    if row["image"]["sha256"] != metadata["image_sha256"] or metadata["crop_contract"] != CROP_CONTRACT:
        raise ValueError("actual remote crop provenance mismatch")
    patch_path = args.parity_row.parent / metadata["patch_path"]
    if sha(patch_path) != metadata["patch_sha256"]:
        raise ValueError("actual remote patch SHA mismatch")
    reader = e.ImageReader(args.manifest.parent)
    try:
        original_bgr = reader.read(row)
    finally:
        reader.close()
    rgb = cv2.cvtColor(original_bgr, cv2.COLOR_BGR2RGB)
    offline_bgr = cv2.imread(str(patch_path), cv2.IMREAD_COLOR)
    if offline_bgr is None:
        raise ValueError("actual remote patch cannot decode")
    offline = cv2.cvtColor(offline_bgr, cv2.COLOR_BGR2RGB)
    online = extract_patch_rgb(rgb, (metadata["candidate"]["x"], metadata["candidate"]["y"]))
    if online.shape != offline.shape:
        raise ValueError("remote and online patch shapes differ")
    difference = np.abs(offline.astype(np.int16) - online.astype(np.int16))
    maximum = int(difference.max())
    result = {"status": "BIT_EXACT" if maximum == 0 else "NOT_BIT_EXACT_RECORDED_IMPLEMENTATION_DIFFERENCE",
              "source_sample_id": row["sample_id"], "image_sha256": metadata["image_sha256"],
              "actual_remote_patch_sha256": metadata["patch_sha256"], "crop_contract": CROP_CONTRACT,
              "candidate": metadata["candidate"], "max_abs_rgb_difference": maximum,
              "changed_channel_values": int(np.count_nonzero(difference)),
              "max_abs_tensor_difference": float(np.abs(patch_to_chw(offline) - patch_to_chw(online)).max()),
              "actual_remote_png_used": True, "GT_used_to_select_crop": False}
    if args.parity_isolation.exists():
        result["separate_cross_environment_isolation"] = json.loads(args.parity_isolation.read_text(encoding="utf-8"))
    # One uint8 level was isolated before this experiment to OpenCV4/5 remap;
    # do not silently permit a larger or differently shaped mismatch.
    if maximum > 1:
        raise ValueError(f"unexpected offline/online patch mismatch: {maximum}")
    return result


def run_online(model, image_bgr, candidates, minimum_probability):
    """GT-free adapter; the timer includes original RGB conversion and outputs."""
    started = perf_counter()
    rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    points = [{**{k: v for k, v in p.items() if k != "xy_full"},
               "x": p["xy_full"][0], "y": p["xy_full"][1]} for p in candidates]
    transformed = perf_counter()
    result = refine_candidates(model, rgb, points, batch_size=16, min_probability=minimum_probability)
    updated = []
    for old, new in zip(candidates, result["candidates"]):
        updated.append({**old, "xy_full": [new["x"], new["y"]], "patch_refinement": new["patch_refinement"]})
    finished = perf_counter()
    # Validation remains inside the reusable online wrapper's reported time.
    if len(updated) != len(candidates) or result["candidate_count"] != len(candidates):
        raise ValueError("refinement truncated or added candidates")
    for old, new in zip(candidates, updated):
        if old["kind"] != new["kind"] or old["confidence"] != new["confidence"]:
            raise ValueError("refinement changed detector class or confidence")
        if not new["patch_refinement"]["accepted"] and new["xy_full"] != old["xy_full"]:
            raise ValueError("rejected refinement failed exact original-coordinate fallback")
    checked = perf_counter()
    return updated, {**result["timing_ms"], "rgb_and_input_adaptation": (transformed - started) * 1000,
                     "output_adaptation": (finished - transformed) * 1000 - result["timing_ms"]["total"],
                     "contract_check": (checked - finished) * 1000,
                     "total_decoded_bgr_to_refined_candidates": (checked - started) * 1000}, result["refined_count"]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", type=Path, default=Path("artifacts/training/point_patch_refiner_round5/completed/best.pt"))
    p.add_argument("--cache", type=Path, default=Path("artifacts/vision_cpu/cube_points_confidence_round4/D_map.jsonl"))
    p.add_argument("--manifest", type=Path, default=Path("external/evaluation_dev_full412/evaluation_manifest.jsonl"))
    p.add_argument("--parity-row", type=Path, default=Path("artifacts/training/point_patch_refiner_round5/data_audit/sample_val.json"))
    p.add_argument("--parity-isolation", type=Path, default=Path("artifacts/analysis/learned_point_patch_review_round5/decoded_source_isolation.json"))
    p.add_argument("--output", type=Path, default=Path("artifacts/vision_cpu/learned_patch_refiner_round5"))
    p.add_argument("--freeze-only", action="store_true")
    p.add_argument("--random-smoke", action="store_true", help="3-frame functionality only; no trained-weight or accuracy claim")
    args = p.parse_args()
    frozen = protocol(args)
    args.output.mkdir(parents=True, exist_ok=True)
    plan_path = args.output / "protocol.json"
    if plan_path.exists():
        if json.loads(plan_path.read_text(encoding="utf-8")) != frozen:
            raise ValueError("preregistered protocol changed; use a reviewed new output")
    elif args.freeze_only:
        e.write_json(plan_path, frozen)
    else:
        raise ValueError("freeze the protocol with --freeze-only first")
    if args.freeze_only:
        print(json.dumps({"status": "PREREGISTERED", "protocol_sha256": sha(plan_path)}))
        return
    rows = read_jsonl(args.manifest)
    cache = read_jsonl(args.cache)
    records = {r["sample_id"]: r for r in rows}
    if len(rows) != 412 or len(records) != 412 or len(cache) != 412 or {r["sample_id"] for r in cache} != set(records):
        raise ValueError("incomplete or duplicated real412 inputs")
    if sum(len(r["points"]) for r in rows) != 2432:
        raise ValueError("unexpected manual GT denominator")
    for cached in cache:
        if cached["manual_points"] != records[cached["sample_id"]]["points"]:
            raise ValueError("manual GT differs from original manifest")
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    cv2.setNumThreads(1)
    torch.manual_seed(20260912)
    if args.random_smoke:
        model = PointPatchRefiner("tiny").eval()
        # Nonzero output weights exercise movement and rejection, not only identity.
        torch.nn.init.normal_(model.output.weight, mean=0, std=.02)
        selected = cache[:3]
        checkpoint = None
    else:
        model = load_refiner(args.checkpoint)
        saved = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
        data_summary = json.loads((args.parity_row.parent / "summary.json").read_text(encoding="utf-8"))
        if int(saved.get("epoch", 0)) < 1 or saved.get("manifest_sha256") != data_summary["manifest_sha256"]:
            raise ValueError("checkpoint is not a trained epoch bound to the audited real patch manifest")
        selected = cache
        checkpoint = {"path": str(args.checkpoint.resolve()), "sha256": sha(args.checkpoint),
                      "epoch": saved["epoch"], "training_manifest_sha256": saved["manifest_sha256"]}
    dest = args.output / ("random_smoke3" if args.random_smoke else "full412")
    dest.mkdir(parents=True, exist_ok=False)
    code = [Path(__file__), ROOT / "tools/evaluate_point_patch_refine.py", ROOT / "tools/evaluate_cube_cascade.py",
            *sorted((ROOT / "training/point_patch_refiner").glob("*.py"))]
    bindings = {"protocol_sha256": sha(plan_path), "checkpoint": checkpoint,
                "source_sha256": {str(path.relative_to(ROOT)): sha(path) for path in code},
                "model": model.specification(), "trained_weights_used": not args.random_smoke,
                "random_smoke_is_not_accuracy_or_benchmark": bool(args.random_smoke)}
    e.write_json(dest / "run_bindings.json", bindings)
    parity = check_actual_remote_crop(args, records)
    e.write_json(dest / "actual_remote_crop_parity.json", parity)
    arms = [(threshold, gate, minimum) for threshold in THRESHOLDS for gate, minimum in GATES]
    names = [arm_name(t, g) for t, g, _ in arms]
    streams = {name: (dest / f"{name}.jsonl").open("w", encoding="utf-8") for name in names}
    stream_baseline = {t: (dest / f"conf{int(t * 100):02d}_baseline.jsonl").open("w", encoding="utf-8") for t in THRESHOLDS}
    baseline_metrics, candidate_metrics = defaultdict(list), defaultdict(list)
    measurements, by_video = defaultdict(list), defaultdict(lambda: defaultdict(list))
    transitions, accepted_counts = defaultdict(Counter), Counter()
    reader = e.ImageReader(args.manifest.parent)
    try:
        first = reader.read(records[selected[0]["sample_id"]])
        first_candidates = [p for p in selected[0]["points"] if p["confidence"] > .05]
        for _ in range(frozen["warmup_calls"]):
            run_online(model, first, first_candidates, .5)
        if args.random_smoke and first_candidates:
            # Exercise both partial batches and overflow without dropping a point.
            overflow = [first_candidates[i % len(first_candidates)] for i in range(33)]
            expanded, _, _ = run_online(model, first, overflow, None)
            if len(expanded) != 33:
                raise ValueError("batch overflow functionality failed")
        for index, cached in enumerate(selected):
            record = records[cached["sample_id"]]
            tick = perf_counter()
            image = reader.read(record)
            measurements["read_hash_decode"].append((perf_counter() - tick) * 1000)
            baseline = {}
            for threshold in THRESHOLDS:
                points = [p for p in cached["points"] if p["confidence"] > threshold]
                metrics, correctness = score(record["points"], points)
                baseline[threshold] = (points, metrics, correctness)
                baseline_metrics[threshold].append(metrics)
                by_video[f"conf{int(threshold * 100):02d}_baseline"][str(record["video_id"])].append(metrics)
                stream_baseline[threshold].write(json.dumps({"sample_id": record["sample_id"], "video_id": record["video_id"],
                                                             "predicted_points": points, "point_metrics": metrics}, allow_nan=False) + "\n")
            rotation = index % len(arms)
            for threshold, gate, minimum in arms[rotation:] + arms[:rotation]:
                name = arm_name(threshold, gate)
                before, _, before_good = baseline[threshold]
                after, timing, accepted_count = run_online(model, image, before, minimum)
                metrics, after_good = score(record["points"], after)
                paired = {}
                for kind in e.KINDS:
                    for radius in (2, 5):
                        a, b = before_good[kind][radius], after_good[kind][radius]
                        for label, flags in (("improved", ~a & b), ("regressed", a & ~b)):
                            key = f"{kind}_{label}_at_{radius}px"
                            paired[key] = int(flags.sum())
                            transitions[name][key] += paired[key]
                candidate_metrics[name].append(metrics)
                measurements[name].append(timing)
                accepted_counts[name] += accepted_count
                by_video[name][str(record["video_id"])].append(metrics)
                streams[name].write(json.dumps({"sample_id": record["sample_id"], "video_id": record["video_id"],
                                                "predicted_points": after, "point_metrics": metrics,
                                                "paired_GT_threshold_changes": paired, "timing_ms": timing,
                                                "accepted_corrections": accepted_count, "retained_candidate_count": len(after),
                                                "facelet_acceptance": "NOT_EVALUATED"}, ensure_ascii=False, allow_nan=False) + "\n")
            if (index + 1) % 100 == 0:
                print(json.dumps({"processed": index + 1}), flush=True)
    finally:
        reader.close()
        for stream in [*streams.values(), *stream_baseline.values()]:
            stream.close()
    report = {"status": "RANDOM_FUNCTIONALITY_ONLY_NOT_ACCURACY_NOT_BENCHMARK" if args.random_smoke else "COMPLETED_FULL412_TRAINED_CPU_REFINEMENT",
              "frames": len(selected), "bindings": bindings,
              "baseline": {f"conf{int(t * 100):02d}": summarize(v) for t, v in baseline_metrics.items()},
              "candidates": {name: {"metrics": summarize(candidate_metrics[name]), "accepted_corrections": accepted_counts[name],
                                     "paired_GT_threshold_changes": dict(transitions[name]),
                                     "timing_ms": {key: e.percentiles([v[key] for v in measurements[name]]) for key in measurements[name][0]}}
                             for name in names},
              "by_video": {name: {video: summarize(v) for video, v in videos.items()} for name, videos in by_video.items()},
              "read_hash_decode_ms": e.percentiles(measurements["read_hash_decode"]),
              "timing_scope": frozen["timing_scope"], "runtime": {"python": sys.version, "torch": str(torch.__version__),
                  "opencv": cv2.__version__, "numpy": np.__version__, "platform": platform.platform(),
                  "torch_threads": torch.get_num_threads(), "opencv_threads": cv2.getNumThreads()},
              "offline_online_crop": parity, "independent_blind_test": False,
              "facelet_acceptance": frozen["facelet_acceptance"], "deployment_changed": False}
    e.write_json(dest / "summary.json", report)
    e.write_json(dest / "artifact_manifest.json", {"protocol_sha256": sha(plan_path),
                 "files": {path.name: sha(path) for path in sorted(dest.iterdir()) if path.is_file()}})
    print(json.dumps({"status": report["status"], "frames": len(selected),
                      "baseline": {k: v["combined"] for k, v in report["baseline"].items()},
                      "candidates": {k: {"metrics": v["metrics"]["combined"], "paired": v["paired_GT_threshold_changes"],
                                           "incremental_ms": v["timing_ms"]["total_decoded_bgr_to_refined_candidates"]}
                                     for k, v in report["candidates"].items()}}, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
