"""Complete actual-candidate CPU preflight; random weights do not imply accuracy."""
from __future__ import annotations
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import platform
import sys
from time import perf_counter_ns
import cv2
import numpy as np
import torch
from torch import nn
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from training.context_point_refiner_round6.model import ContextPointRefiner, fuse_for_cpu
from training.context_point_refiner_round6.inference import refine_candidates, load_context_refiner
from tools.evaluate_cube_cascade import ImageReader


def rows(path):
    return [json.loads(line) for line in path.read_text(encoding="utf8").splitlines() if line.strip()]


def mac_report(model):
    counted, handles = {}, []
    for name, module in model.named_modules():
        if isinstance(module, (nn.Conv2d, nn.Linear)):
            def record(mod, inputs, output, name=name):
                per_output = mod.in_features if isinstance(mod, nn.Linear) else mod.in_channels // mod.groups * np.prod(mod.kernel_size)
                counted[name] = int(output.numel() * per_output)
            handles.append(module.register_forward_hook(record))
    with torch.inference_mode():
        model(torch.rand(1, 3, 128, 128), torch.rand(16, 3, 48, 48), torch.rand(16, 6), torch.zeros(16, dtype=torch.long))
    for handle in handles:
        handle.remove()
    return {"macs_one_roi_plus16_points": sum(counted.values()), "conv_linear_macs": counted,
            "excluded": "interpolation,normalization,activation,distribution_decode_and_crop"}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest", type=Path, default=ROOT / "external/evaluation_dev_full412/evaluation_manifest.jsonl")
    p.add_argument("--cache", type=Path, default=ROOT / "artifacts/vision_cpu/cube_points_confidence_round4/D_map.jsonl")
    p.add_argument("--rois", type=Path, default=ROOT / "artifacts/training/cube_points_roi_v3/completed/evaluations/cube_points_roi_v3/roi_distill/best/frames.jsonl")
    p.add_argument("--output", type=Path, default=ROOT / "artifacts/vision_cpu/context_point_refiner_round6/cpu_gate")
    p.add_argument("--checkpoint", type=Path)
    p.add_argument("--backend", choices=("torch", "openvino"), default="torch")
    p.add_argument("--frames", type=int, default=412)
    p.add_argument("--threads", type=int, default=4)
    args = p.parse_args(argv)
    if args.threads != 4 or not 1 <= args.frames <= 412:
        raise ValueError("round6 gate is bounded to four CPU threads and at most412 frames")
    torch.set_num_threads(4); torch.set_num_interop_threads(1); cv2.setNumThreads(1); torch.manual_seed(20260912)
    model = ContextPointRefiner().eval()
    params, operations = model.specification(), mac_report(model)
    fused = load_context_refiner(args.checkpoint) if args.checkpoint else fuse_for_cpu(model)
    with torch.inference_mode():
        inputs = (torch.rand(1, 3, 128, 128), torch.rand(16, 3, 48, 48), torch.rand(16, 6), torch.zeros(16, dtype=torch.long))
        if not args.checkpoint:
            original, converted = model(*inputs), fused(*inputs)
            parity = max(float((a - b).abs().max()) for a, b in zip(original, converted))
        else:
            parity = None
    records, cache, roi_rows = rows(args.manifest), rows(args.cache), rows(args.rois)
    images = {r["sample_id"]: r for r in records}
    rois = {r["sample_id"]: {str(x["crop_id"]): x["roi_xyxy"] for x in r["predicted_rois"]} for r in roi_rows}
    if len(cache) != 412 or set(images) != {r["sample_id"] for r in cache} or set(images) != set(rois):
        raise ValueError("full412 source coverage differs")
    def candidates_for(cached):
        return [{"x": point["xy_full"][0], "y": point["xy_full"][1],
                 **{key: value for key, value in point.items() if key != "xy_full"}}
                for point in cached["points"] if point["confidence"] > .05]
    backend_parity = None
    if args.backend == "openvino":
        from training.context_point_refiner_round6.openvino import build_openvino_refiner, check_output_parity
        reference = fused
        export_dir = args.output / ("openvino_" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ"))
        fused = build_openvino_refiner(reference, export_dir)
        backend_parity = check_output_parity(reference, fused)
        max_coordinate_error = 0.
        checked_points = 0
        parity_reader = ImageReader(args.manifest.parent)
        try:
            for cached in cache[:args.frames]:
                sid = cached["sample_id"]
                rgb = cv2.cvtColor(parity_reader.read(images[sid]), cv2.COLOR_BGR2RGB)
                points = candidates_for(cached)
                a = refine_candidates(reference, rgb, points, rois[sid], min_probability=None)
                b = refine_candidates(fused, rgb, points, rois[sid], min_probability=None)
                if a["candidate_count"] != b["candidate_count"] or a["candidate_count"] != len(points):
                    raise ValueError("backend changed candidate count")
                for original, converted in zip(a["candidates"], b["candidates"]):
                    if original["kind"] != converted["kind"] or original["confidence"] != converted["confidence"]:
                        raise ValueError("backend changed candidate semantic contract")
                    error = float(np.max(np.abs(np.asarray([original['x'],original['y']])-np.asarray([converted['x'],converted['y']]))))
                    max_coordinate_error = max(max_coordinate_error, error)
                    checked_points += 1
        finally:
            parity_reader.close()
        if max_coordinate_error > .001:
            raise ValueError(f"full actual-candidate backend parity failed: {max_coordinate_error}")
        backend_parity["full_frame_comparison"] = {"frames": args.frames, "points": checked_points,
                                                  "max_coordinate_error_px": max_coordinate_error, "tolerance_px": .001}
        (export_dir / "parity.json").write_text(json.dumps(backend_parity, indent=2), encoding="utf8")
    reader = ImageReader(args.manifest.parent)
    measurements = []
    try:
        for index, cached in enumerate(cache[:args.frames]):
            sid = cached["sample_id"]
            image_bgr = reader.read(images[sid])
            candidates = candidates_for(cached)
            if index == 0:
                for _ in range(10):
                    refine_candidates(fused, cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB), candidates, rois[sid], min_probability=None)
            start = perf_counter_ns()
            rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
            result = refine_candidates(fused, rgb, candidates, rois[sid], min_probability=None)
            total = (perf_counter_ns() - start) / 1e6
            if result["candidate_count"] != len(candidates):
                raise ValueError("candidate count changed")
            measurements.append({"sample_id": sid, "candidates": len(candidates), "rois": result["context_count"],
                                 "total_with_rgb_ms": total, "components_ms": result["timing_ms"]})
    finally:
        reader.close()
    times = [r["total_with_rgb_ms"] for r in measurements]
    report = {"schema": "context-point-round6-cpu-gate-v1", "frames": len(measurements), "model": params, "operations": operations,
              "backend": args.backend + "_fp32_cpu_bn_fused", "threads": 4, "batch": 16, "weights_trained": bool(args.checkpoint),
              "backend_parity": backend_parity,
              "openvino_export": getattr(fused, "export_manifest", None),
              "accuracy_claim": False, "gate_limit_ms": 10., "latency_ms": dict(zip(("p50", "p95", "p99"), map(float, np.percentile(times, (50, 95, 99))))),
              "timing_scope": "decoded_BRG_to_RGB_shared_context_local_patches_all_batches_heatmap_decode",
              "batch_overflow": "all_candidates_in_batches16_tail_padded8_if_le8_no_truncation", "fusion_max_abs_error": parity,
              "runtime": {"torch": str(torch.__version__), "opencv": cv2.__version__, "platform": platform.platform()},
              "inputs_sha256": {str(path): hashlib.sha256(path.read_bytes()).hexdigest() for path in (args.manifest, args.cache, args.rois)},
              "source_sha256": {str(path): hashlib.sha256(path.read_bytes()).hexdigest() for path in (ROOT / "training/context_point_refiner_round6").glob("*.py")},
              "measurements": measurements}
    report["gate_result"] = ("PASS" if report["latency_ms"]["p95"] < 10 else "FAIL") if len(measurements) == 412 else "PARTIAL_NOT_ACCEPTANCE"
    args.output.mkdir(parents=True, exist_ok=True)
    path = args.output / (datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ") + ".json")
    path.write_text(json.dumps(report, indent=2), encoding="utf8")
    print(json.dumps({key: value for key, value in report.items() if key != "measurements"}, indent=2))
    print(str(path))


if __name__ == "__main__":
    main()
