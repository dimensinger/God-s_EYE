"""Isolated laptop CPU gate for the experimental 48px patch refiner."""
from __future__ import annotations

import argparse
import copy
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import platform
import sys
import time

import numpy as np
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from training.point_patch_refiner.model import PointPatchRefiner
from training.point_patch_refiner.data import sha256_file


def count_macs(model, patches, kinds):
    entries, handles = [], []
    def hook(name):
        def record(module, inputs, output):
            if isinstance(module, nn.Conv2d):
                per_output = module.kernel_size[0] * module.kernel_size[1] * module.in_channels // module.groups
                macs = output.numel() * per_output
            else:
                macs = output.numel() * module.in_features
            entries.append({"layer": name, "macs": macs})
        return record
    for name, module in model.named_modules():
        if isinstance(module, (nn.Conv2d, nn.Linear)):
            handles.append(module.register_forward_hook(hook(name)))
    with torch.inference_mode():
        model(patches, kinds)
    for handle in handles:
        handle.remove()
    return {"convention": "multiply_accumulates_conv_and_linear_excludes_activation_bn_and_decode",
            "macs_per_patch": sum(entry["macs"] for entry in entries) // len(patches),
            "macs_per_batch": sum(entry["macs"] for entry in entries), "layers": entries}


def fuse_model(model):
    result = copy.deepcopy(model).eval()
    for index in (0, 3, 6):
        result.features[index] = torch.nn.utils.fuse_conv_bn_eval(result.features[index], result.features[index + 1])
        result.features[index + 1] = nn.Identity()
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "artifacts/vision_cpu/point_patch_refiner_round5")
    parser.add_argument("--variant", choices=("tiny", "micro"), default="tiny")
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--backend", choices=("torch", "openvino"), default="torch")
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--iterations", type=int, default=200)
    parser.add_argument("--warmup", type=int, default=40)
    parser.add_argument("--count-only", action="store_true")
    args = parser.parse_args(argv)
    if not 1 <= args.threads <= 4 or not 1 <= args.batch <= 64 or not 20 <= args.iterations <= 2000:
        raise ValueError("bounded CPU benchmark requires threads1..4, batch1..64, iterations20..2000")
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    torch.manual_seed(20260912)
    model = PointPatchRefiner(args.variant).eval()
    checkpoint_sha = None
    if args.checkpoint:
        checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
        specification = checkpoint["specification"]
        model = PointPatchRefiner(specification["variant"], specification["max_offset_px"]).eval()
        model.load_state_dict(checkpoint["state_dict"], strict=True)
        checkpoint_sha = sha256_file(args.checkpoint)
    else:
        # The training constructor has an identity correction head. Use a nonzero
        # head only on this untrained timing specimen so parity is informative and
        # graph compilers cannot simplify a constant zero output.
        with torch.no_grad():
            model.output.weight.normal_(0, 0.005)
            model.output.bias.copy_(torch.tensor([0.01, -0.01, 0.02]))
    patches = torch.rand(args.batch, 3, 48, 48)
    kinds = torch.eye(2)[torch.arange(args.batch) % 2]
    report = {"schema": "point-patch-cpu-gate-v1", "measured_at_utc": datetime.now(timezone.utc).isoformat(),
              "model": model.specification(), "checkpoint_sha256": checkpoint_sha,
              "weights_trained": bool(checkpoint_sha), "batch": args.batch, "threads": args.threads,
              "benchmark_head": "checkpoint" if checkpoint_sha else "seeded_nonzero_for_parity_not_training_initialization",
              "dtype": "float32", "device": "CPU", "backend": args.backend,
              "host": {"platform": platform.platform(), "processor": os.environ.get("PROCESSOR_IDENTIFIER", platform.processor()),
                       "logical_cpus": os.cpu_count()}, "torch_version": str(torch.__version__),
              "operations": count_macs(model, patches, kinds),
              "timing_scope": "network_only_all_patches_in_one_batch_excludes_crop_decode_and_candidate_selection",
              "gate": {"batch": 16, "threads": 4, "warm_p95_max_ms": 2.0},
              "accuracy_status": "NOT_TESTED_BY_TIMING_EXPERIMENT"}
    if not args.count_only:
        deployment = fuse_model(model)
        with torch.inference_mode():
            reference = model(patches, kinds)
            fused = deployment(patches, kinds)
            report["bn_fusion_max_abs_error"] = max(float((a - b).abs().max()) for a, b in zip(reference, fused))
        if args.backend == "torch":
            def infer():
                return deployment(patches, kinds)
        else:
            import openvino as ov
            converted = ov.convert_model(deployment, example_input=(patches, kinds))
            compiled = ov.Core().compile_model(converted, "CPU", {
                "INFERENCE_NUM_THREADS": args.threads, "NUM_STREAMS": 1,
                "INFERENCE_PRECISION_HINT": "f32", "PERFORMANCE_HINT": "LATENCY"})
            request = compiled.create_infer_request()
            inputs = [patches.numpy(), kinds.numpy()]
            def infer():
                return request.infer(inputs, share_inputs=True)
            report["openvino_version"] = ov.__version__
        with torch.inference_mode():
            for _ in range(args.warmup):
                infer()
            measurements = []
            for _ in range(args.iterations):
                started = time.perf_counter_ns()
                infer()
                measurements.append((time.perf_counter_ns() - started) / 1e6)
        report.update(warmup=args.warmup, iterations=args.iterations,
                      latency_ms={"p50": float(np.percentile(measurements, 50)),
                                  "p95": float(np.percentile(measurements, 95)),
                                  "p99": float(np.percentile(measurements, 99))},
                      raw_latency_ms=measurements)
        applicable = args.batch == 16 and args.threads == 4
        report["gate_result"] = ("PASS" if report["latency_ms"]["p95"] <= 2.0 else "FAIL") if applicable else "NOT_APPLICABLE"
    else:
        report["gate_result"] = "NOT_RUN"
    args.output.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    path = args.output / f"{model.variant}_{args.backend}_{stamp}.json"
    path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({key: value for key, value in report.items() if key != "raw_latency_ms"}, indent=2))
    print(f"report: {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
