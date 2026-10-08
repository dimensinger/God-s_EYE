"""Export one trained checkpoint with its CPU inference contract and provenance."""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("use a new export directory")
    import numpy as np
    import torch
    import onnx
    import onnxruntime as ort
    from training.cube_perception.model import SmallCubePerception
    torch.set_num_threads(2)
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    size, backbone = int(checkpoint["size"]), checkpoint["backbone"]
    model = SmallCubePerception(backbone).eval()
    model.load_state_dict(checkpoint["model"], strict=True)
    torch.manual_seed(20260911)
    example = torch.rand(1, 3, size, size)
    args.output.mkdir(parents=True)
    graph = args.output / "cube_student.onnx"
    with torch.inference_mode():
        reference = [value.numpy() for value in model(example)]
        torch.onnx.export(model, example, str(graph), input_names=["image"],
                          output_names=["heatmap", "offset", "mask"], opset_version=17, dynamo=False)
    onnx.checker.check_model(str(graph))
    options = ort.SessionOptions()
    options.intra_op_num_threads, options.inter_op_num_threads = 2, 1
    session = ort.InferenceSession(str(graph), sess_options=options, providers=["CPUExecutionProvider"])
    errors = [float(np.max(np.abs(a-b))) for a, b in zip(reference, session.run(None, {"image": example.numpy()}))]
    if max(errors) > 1e-4:
        raise RuntimeError(f"export parity failed: {errors}")
    config = checkpoint.get("config", {})
    manifest = {"schema": "cube_shared_heads_v1", "onnx_file": graph.name,
                "onnx_sha256": hashlib.sha256(graph.read_bytes()).hexdigest(),
                "checkpoint_sha256": hashlib.sha256(args.checkpoint.read_bytes()).hexdigest(),
                "backbone": backbone, "input_size": size, "class_order": ["vertex", "center"],
                "input": "RGB_float32_0_1", "preprocess": "opencv_resize_half_pixel_letterbox_114",
                "mask_trained": config.get("mask_training_count", 0) > 0,
                "quality_status": "UNVERIFIED_MISSING_INDEPENDENT_FACELET_GT",
                "calibration_status": "UNCALIBRATED", "epoch": checkpoint["epoch"],
                "training_config": config, "model": model.manifest(), "export_max_abs_error": errors,
                "versions": {"torch": str(torch.__version__), "onnx": onnx.__version__, "onnxruntime": ort.__version__}}
    (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2, allow_nan=False), encoding="utf-8")
    print(json.dumps({"manifest": str(args.output / "manifest.json"), "export_max_abs_error": errors}))


if __name__ == "__main__":
    main()
