#!/usr/bin/env python3
"""Export and check one cascade component using existing CPU dependencies.

The short operator measurements exclude camera decode, localization, cropping,
pre/postprocessing and the pose solver. Random tensors test numerical export
parity, not recognition accuracy. No training, downloading or installation.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import gc
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import platform
import shutil
import sys
from time import perf_counter

NAMES = {"locator": {0: "cube"}, "points": {0: "center", 1: "vertex"}, "segmentation": {0: "cube"}}
SIZES = {"locator": 320, "points": 256, "segmentation": 256}


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def statistics(np, reference, candidate):
    if reference.shape != candidate.shape or reference.dtype != np.float32 or candidate.dtype != np.float32:
        raise ValueError("reference/candidate output shape or FP32 dtype mismatch")
    if not np.isfinite(reference).all() or not np.isfinite(candidate).all():
        raise ValueError("nonfinite runtime output")
    delta = np.abs(candidate.astype(np.float64) - reference.astype(np.float64))
    return {"max_abs": float(delta.max(initial=0)), "mean_abs": float(delta.mean()) if delta.size else 0.0,
            "max_relative_denominator_floor_1e_6": float((delta / np.maximum(np.abs(reference), 1e-6)).max(initial=0))}


def compare_outputs(np, reference, candidate, stage, original_hw, input_size=None, class_count=None):
    if len(reference) != len(candidate):
        raise ValueError("runtime output count differs from export-mode PyTorch")
    count = len(NAMES[stage]) if class_count is None else int(class_count)
    raw_ref, raw_candidate = reference[0], candidate[0]
    expected_channels = 4 + count + (32 if stage == "segmentation" else 0)
    if raw_ref.ndim != 3 or raw_ref.shape[0] != 1 or raw_ref.shape[1] != expected_channels:
        raise ValueError(f"unexpected raw export shape: {raw_ref.shape}")
    overall = [statistics(np, r, c) for r, c in zip(reference, candidate)]
    box = statistics(np, raw_ref[:, :4], raw_candidate[:, :4])
    height, width = original_hw
    size = SIZES[stage] if input_size is None else int(input_size)
    ratio = min(size / height, size / width)
    # The identical letterbox inverse offset cancels in a difference. This
    # checks *unclipped* xywh at every anchor under the specified HD geometry.
    box["inverse_letterbox_scale"] = 1.0 / ratio
    box["assumed_original_hw"] = list(original_hw)
    box["max_abs_original_px"] = box["max_abs"] / ratio
    box["strict_threshold_original_px"] = 0.05
    box["passed"] = box["max_abs_original_px"] < 0.05
    scores = statistics(np, raw_ref[:, 4:4 + count], raw_candidate[:, 4:4 + count])
    scores.update(atol=1e-5, rtol=1e-4)
    scores["passed"] = bool(np.allclose(raw_ref[:, 4:4 + count], raw_candidate[:, 4:4 + count], atol=1e-5, rtol=1e-4))
    report = {"output_shapes": [list(v.shape) for v in reference], "overall": overall,
              "box_xywh": box, "class_probabilities": scores}
    passed = box["passed"] and scores["passed"]
    if stage == "segmentation":
        for label, r, c in (("mask_coefficients", raw_ref[:, 4 + count:], raw_candidate[:, 4 + count:]),
                            ("mask_prototypes", reference[1], candidate[1])):
            detail = statistics(np, r, c)
            detail.update(atol=1e-4, rtol=2e-4)
            detail["passed"] = bool(np.allclose(r, c, atol=1e-4, rtol=2e-4))
            report[label] = detail
            passed = passed and detail["passed"]
    report["passed"] = passed
    return report


def run(args):
    output = args.output.resolve()
    checkpoint = args.checkpoint.resolve()
    required = ("numpy", "torch", "ultralytics", "onnx", "onnxruntime", "openvino", "psutil")
    missing = [name for name in required if importlib.util.find_spec(name) is None]
    if missing:
        raise RuntimeError(f"required existing dependencies are missing: {missing}; no installation attempted")
    source_sha = sha256(checkpoint)
    size = SIZES[args.stage] if args.size is None else int(args.size)
    if args.checkpoint_sha256 and source_sha != args.checkpoint_sha256.lower():
        raise ValueError("checkpoint SHA256 differs from the expected value")
    config = output / "ultralytics_config"
    config.mkdir()
    os.environ.update({"YOLO_CONFIG_DIR": str(config), "YOLO_AUTOINSTALL": "false", "YOLO_OFFLINE": "true",
                       "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"})
    import numpy as np
    import torch
    import onnx
    import onnxruntime as ort
    import openvino as ov
    import psutil
    from importlib import metadata
    from ultralytics import YOLO
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    copied = output / (args.stage + ".pt")
    shutil.copyfile(checkpoint, copied)
    if sha256(copied) != source_sha:
        raise RuntimeError("checkpoint copy differs from original")
    model = YOLO(str(copied), task="segment" if args.stage == "segmentation" else "detect")
    names = {int(k): str(v) for k, v in model.names.items()}
    allowed_names = [NAMES[args.stage]]
    if args.stage == "points":
        allowed_names.append({0: "cube", 1: "center", 2: "vertex"})
    if names not in allowed_names:
        raise ValueError(f"checkpoint names {names} differ from expected {NAMES[args.stage]}")
    class_count = len(names)
    expected_strides = [4, 8, 16, 32] if args.stage == "points" else [8, 16, 32]
    if model.model.stride.tolist() != expected_strides:
        raise ValueError("checkpoint strides differ from cascade architecture")
    captured = {}

    def capture_exporter(exporter):
        # Use the actual fused model with precisely the exporter's Detect flags;
        # avoid comparing a different regular-inference forward implementation.
        captured["model"] = exporter.model

    model.add_callback("on_export_end", capture_exporter)
    started = perf_counter()
    exported = Path(model.export(format="onnx", imgsz=size, batch=1, dynamic=False,
                               simplify=False, opset=17, nms=False, device="cpu", half=False)).resolve()
    export_seconds = perf_counter() - started
    if exported != copied.with_suffix(".onnx"):
        raise RuntimeError("ONNX export wrote to an unexpected path")
    graph = onnx.load(str(exported))
    onnx.checker.check_model(graph)
    input_shape = [d.dim_value for d in graph.graph.input[0].type.tensor_type.shape.dim]
    expected_shape = [1, 3, size, size]
    if len(graph.graph.input) != 1 or input_shape != expected_shape:
        raise ValueError("ONNX input is not the required static batch-one tensor")
    for node in [*graph.graph.input, *graph.graph.output]:
        if node.type.tensor_type.elem_type != onnx.TensorProto.FLOAT:
            raise ValueError("ONNX input/output is not FP32")
    if any(t.data_type in {onnx.TensorProto.FLOAT16, onnx.TensorProto.BFLOAT16} for t in graph.graph.initializer):
        raise ValueError("ONNX contains half-precision weights")
    xml = output / (args.stage + "_fp32.xml")
    ov_model = ov.convert_model(str(exported))
    ov.save_model(ov_model, str(xml), compress_to_fp16=False)
    if any(str(operation.get_output_element_type(i)) in {"<Type: 'float16'>", "<Type: 'bfloat16'>"}
           for operation in ov_model.get_ops() for i in range(operation.get_output_size())):
        raise ValueError("OpenVINO graph contains half-precision intermediates")
    generator = np.random.default_rng(20260911)
    inputs = [generator.random(expected_shape, dtype=np.float32) for _ in range(2)]
    np.savez_compressed(output / "parity_inputs.npz", input0=inputs[0], input1=inputs[1])
    reference_model = captured["model"].cpu().float().eval()
    references = []
    with torch.inference_mode():
        for array in inputs:
            raw = reference_model(torch.from_numpy(array))
            values = list(raw) if isinstance(raw, (tuple, list)) else [raw]
            if not all(isinstance(v, torch.Tensor) for v in values):
                raise ValueError("captured exporter model did not return raw export tensors")
            references.append([v.detach().cpu().numpy().copy() for v in values])
    np.savez_compressed(output / "parity_reference_outputs.npz",
                        **{f"input{i}_output{j}": v for i, values in enumerate(references) for j, v in enumerate(values)})
    core = ov.Core()
    parity = []
    timings = []
    device_records = []
    # Two reproducible inverse-letterbox scenarios, not real HD photographs.
    original_geometries = [(1080, 1920), (720, 1280)]
    process = psutil.Process()
    for threads in (1, 2, 4):
        options = ort.SessionOptions()
        options.intra_op_num_threads = threads
        options.inter_op_num_threads = 1
        options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        options.add_session_config_entry("session.intra_op.allow_spinning", "0")
        options.add_session_config_entry("session.inter_op.allow_spinning", "0")
        session = ort.InferenceSession(str(exported), sess_options=options, providers=["CPUExecutionProvider"])
        if session.get_providers() != ["CPUExecutionProvider"]:
            raise RuntimeError("unexpected ORT execution provider")
        compiled = core.compile_model(str(xml), "CPU", {"PERFORMANCE_HINT": "LATENCY", "NUM_STREAMS": 1,
                                      "INFERENCE_NUM_THREADS": threads, "INFERENCE_PRECISION_HINT": "f32"})
        actual_precision = compiled.get_property("INFERENCE_PRECISION_HINT")
        if actual_precision != ov.Type.f32 or list(compiled.get_property("EXECUTION_DEVICES")) != ["CPU"]:
            raise RuntimeError("OpenVINO did not honor CPU FP32 inference")
        request = compiled.create_infer_request()
        device_records.append({"threads_requested": threads, "ort_providers": session.get_providers(),
                               "ov_devices": list(compiled.get_property("EXECUTION_DEVICES")),
                               "ov_precision": str(actual_precision),
                               "ov_threads": int(compiled.get_property("INFERENCE_NUM_THREADS")),
                               "ov_streams": int(compiled.get_property("NUM_STREAMS"))})

        def ort_call(array):
            return session.run(None, {session.get_inputs()[0].name: array})

        def ov_call(array):
            request.infer({compiled.input(0): array}, share_inputs=True)
            return [request.get_output_tensor(index).data.copy() for index in range(len(compiled.outputs))]

        for backend, invoke in (("onnxruntime_cpu", ort_call), ("openvino_cpu", ov_call)):
            for index, array in enumerate(inputs):
                detail = compare_outputs(np, references[index], invoke(array), args.stage, original_geometries[index], size, class_count)
                parity.append({"backend": backend, "threads": threads, "input_index": index, **detail})
            for index in range(args.warmup):
                invoke(inputs[index % 2])
            samples = []
            for index in range(args.iterations):
                stamp = perf_counter()
                invoke(inputs[index % 2])
                samples.append((perf_counter() - stamp) * 1000)
            timings.append({"backend": backend, "threads": threads, "warmup": args.warmup,
                            "iterations": args.iterations, "median_ms": float(np.median(samples)),
                            "p95_ms": float(np.percentile(samples, 95)), "min_ms": min(samples), "max_ms": max(samples),
                            "samples_ms": samples, "process_rss_bytes": process.memory_info().rss})
        del request, compiled, session
        gc.collect()
    if sha256(checkpoint) != source_sha:
        raise RuntimeError("original checkpoint changed during export")
    passed = all(item["passed"] for item in parity)
    report = {"schema": "cube-cascade-cpu-export-v1", "status": "EXPORT_PARITY_PASS" if passed else "EXPORT_PARITY_FAIL",
              "stage": args.stage, "utc": datetime.now(timezone.utc).isoformat(),
              "source_checkpoint": {"path": str(checkpoint), "sha256": source_sha, "size_bytes": checkpoint.stat().st_size},
              "class_names": names, "input": {"shape": expected_shape, "dtype": "float32", "layout": "NCHW", "color": "RGB", "range": [0, 1]},
              "outputs": [{"name": node.name, "shape": [d.dim_value for d in node.type.tensor_type.shape.dim]} for node in graph.graph.output],
              "onnx": {"path": str(exported), "sha256": sha256(exported), "opset": 17, "checker": "PASS", "nms_in_graph": False},
              "openvino": {"xml": str(xml), "xml_sha256": sha256(xml), "bin": str(xml.with_suffix(".bin")),
                           "bin_sha256": sha256(xml.with_suffix(".bin")), "compress_to_fp16": False},
              "export_seconds": export_seconds, "parity": parity, "runtime_properties": device_records,
              "operator_timing": {"status": "SHORT_SYNTHETIC_COMPONENT_MEASUREMENT_NOT_END_TO_END_ACCEPTANCE", "measurements": timings,
                                  "includes": "synchronous runtime invocation, input binding and output array materialization",
                                  "excludes": "image decode, letterbox, cube localization/cropping, NMS, mask decode and pose solving"},
              "reference": {"implementation": "exact fused PyTorch exporter.model captured on_export_end", "random_seed": 20260911,
                            "input_count": 2, "inverse_letterbox_geometries_hw": original_geometries,
                            "limitations": "random tensor export checks and explicit HD coordinate transforms; no recognition or facelet IoU validation"},
              "environment": {"python": sys.version, "platform": platform.platform(), "processor": platform.processor(),
                              "physical_cpu_cores": psutil.cpu_count(logical=False), "logical_cpu_cores": psutil.cpu_count(),
                              "memory_bytes": psutil.virtual_memory().total,
                              "versions": {name: metadata.version(name) for name in required}, "automatic_install": False},
              "launcher_sha256": sha256(Path(__file__))}
    write_json(output / "export_manifest.json", report)
    files = []
    for path in sorted(output.rglob("*")):
        if path.is_file():
            files.append({"path": path.relative_to(output).as_posix(), "size_bytes": path.stat().st_size, "sha256": sha256(path)})
    write_json(output / "artifact_manifest.json", {"schema": "cube-cascade-export-artifacts-v1", "files": files})
    print(json.dumps({"status": report["status"], "stage": args.stage, "manifest": str(output / "export_manifest.json"),
                      "parity_cases": len(parity), "timings": [{k: v for k, v in row.items() if k != "samples_ms"} for row in timings]}, indent=2), flush=True)
    if not passed:
        raise RuntimeError("one or more runtime numerical comparisons exceeded the frozen tolerance")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=tuple(NAMES), required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--checkpoint-sha256")
    parser.add_argument("--size", type=int, help="Optional square input size; defaults to the frozen stage size")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--iterations", type=int, default=50)
    args = parser.parse_args()
    if not args.checkpoint.is_file():
        parser.error("checkpoint is missing; nothing was executed")
    if args.output.exists():
        parser.error("output already exists; use a fresh directory")
    if args.warmup < 1 or args.iterations < 2 or (args.size is not None and args.size < 32):
        parser.error("warmup must be positive and iterations at least two")
    args.output.mkdir(parents=True)
    try:
        run(args)
    except BaseException as error:
        write_json(args.output / "failure.json", {"schema": "cube-cascade-export-failure-v1", "stage": args.stage,
                                                 "utc": datetime.now(timezone.utc).isoformat(), "status": "FAILED",
                                                 "error": repr(error), "automatic_install": False})
        raise


if __name__ == "__main__":
    main()
