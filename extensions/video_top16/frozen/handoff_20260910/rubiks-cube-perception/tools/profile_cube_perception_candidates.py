"""Bounded six-candidate untrained operator-cost screen, NOT accuracy evidence."""
from __future__ import annotations
import argparse
import gc
import json
import os
from pathlib import Path
import sys
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--samples", type=int, default=200)
    parser.add_argument("--threads", type=int, choices=(1, 2, 4), default=2)
    args = parser.parse_args()
    if args.samples < 1 or args.output.exists():
        parser.error("positive samples and new output directory required")
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[name] = "1"
    sys.path.insert(0, str(ROOT))
    import numpy as np
    import torch
    import onnxruntime as ort
    import openvino as ov
    import psutil
    from training.cube_perception.model import SmallCubePerception
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    args.output.mkdir(parents=True)
    process = psutil.Process()
    rows = []
    def measure(call):
        for _ in range(20):
            call()
        durations = []
        for _ in range(args.samples):
            start = perf_counter()
            call()
            durations.append((perf_counter()-start)*1000)
        return {"p50_ms": float(np.percentile(durations, 50)), "p95_ms": float(np.percentile(durations, 95)),
                "p99_ms": float(np.percentile(durations, 99)), "durations_ms": durations}
    for backbone in ("A", "B"):
        for size in (160, 192, 256):
            torch.manual_seed(20260911)
            model = SmallCubePerception(backbone).eval()
            tensor = torch.rand(1, 3, size, size)
            path = args.output / f"{backbone}{size}.onnx"
            with torch.inference_mode():
                expected = [x.numpy() for x in model(tensor)]
                torch.onnx.export(model, tensor, str(path), input_names=["image"], output_names=["heatmap", "offset", "mask"],
                                  opset_version=17, dynamo=False)
            opts = ort.SessionOptions()
            opts.intra_op_num_threads = args.threads
            opts.inter_op_num_threads = 1
            opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
            opts.add_session_config_entry("session.intra_op.allow_spinning", "0")
            opts.add_session_config_entry("session.inter_op.allow_spinning", "0")
            session = ort.InferenceSession(str(path), sess_options=opts, providers=["CPUExecutionProvider"])
            if session.get_providers() != ["CPUExecutionProvider"]:
                raise RuntimeError("provider mismatch")
            feed = {"image": tensor.numpy()}
            actual = session.run(None, feed)
            errors = [float(np.max(np.abs(x-y))) for x, y in zip(expected, actual)]
            if max(errors) > 1e-4:
                raise RuntimeError(f"export mismatch: {errors}")
            ort_timing = measure(lambda: session.run(None, feed))
            del session
            gc.collect()
            core = ov.Core()
            compiled = core.compile_model(str(path), "CPU", {"PERFORMANCE_HINT": "LATENCY", "NUM_STREAMS": 1,
                              "INFERENCE_NUM_THREADS": args.threads, "INFERENCE_PRECISION_HINT": "f32"})
            if list(compiled.get_property("EXECUTION_DEVICES")) != ["CPU"]:
                raise RuntimeError("OpenVINO device mismatch")
            request = compiled.create_infer_request()
            ov_feed = {compiled.input(0): tensor.numpy()}
            request.infer(ov_feed, share_inputs=True)
            ov_errors = [float(np.max(np.abs(ref-request.get_output_tensor(i).data))) for i, ref in enumerate(expected)]
            if max(ov_errors) > 1e-4:
                raise RuntimeError(f"OpenVINO mismatch: {ov_errors}")
            ov_timing = measure(lambda: request.infer(ov_feed, share_inputs=True))
            row = {"candidate": f"{backbone}{size}", **model.manifest(), "input_size": size,
                   "threads": args.threads, "samples": args.samples, "warmup": 20,
                   "ort_cpu": ort_timing, "openvino_cpu": ov_timing,
                   "export_max_abs_error": errors, "openvino_max_abs_error": ov_errors,
                   "rss_observed_mb": process.memory_info().rss/1024**2,
                   "status": "UNTRAINED_OPERATOR_SCREEN_NOT_FRESH_OR_ACCURACY_ACCEPTANCE"}
            rows.append(row)
            (args.output / "results.json").write_text(json.dumps(rows, indent=2, allow_nan=False), encoding="utf-8")
            print(json.dumps({"candidate": row["candidate"], "parameters": row["parameters"],
                              "ort_p95_ms": ort_timing["p95_ms"], "ov_p95_ms": ov_timing["p95_ms"]}), flush=True)
            del request, compiled, core, model
            gc.collect()


if __name__ == "__main__":
    main()
