"""Export the two verified cube models at their measured CPU baseline shapes."""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata as metadata
import json
import os
from pathlib import Path
import shutil
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024*1024), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--baseline", type=Path, default=ROOT / "artifacts/vision_cpu/baseline_smoke_20260911_02/summary.json")
    parser.add_argument("--weights", type=Path, default=ROOT / "external/remote_godseye_v1/models")
    args = parser.parse_args()
    if args.output.exists() and any(args.output.iterdir()):
        parser.error("output is nonempty; choose a new export directory")
    baseline = json.loads(args.baseline.read_text(encoding="utf-8"))
    args.output.mkdir(parents=True, exist_ok=True)
    config = (args.output / "ultralytics_config").resolve()
    config.mkdir()
    os.environ["YOLO_CONFIG_DIR"] = str(config)
    os.environ["YOLO_AUTOINSTALL"] = "false"
    for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[name] = "1"
    import torch
    import onnx
    import openvino as ov
    from ultralytics import YOLO
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    records = []
    for name, filename in (("keypoint", "cp_detect_v6.pt"), ("mask", "seg_best_edition3.pt")):
        src = args.weights / filename
        dst = args.output / filename
        shutil.copyfile(src, dst)
        shape = baseline["tensor_shapes"][name]
        if len(shape) != 4 or shape[:2] != [1, 3]:
            raise ValueError(f"invalid measured shape: {shape}")
        model = YOLO(str(dst))
        start = perf_counter()
        onnx_path = Path(model.export(format="onnx", imgsz=shape[2:], batch=1, dynamic=False,
                                     half=False, simplify=False, opset=17, nms=False, device="cpu"))
        graph = onnx.load(str(onnx_path))
        onnx.checker.check_model(graph)
        ov_model = ov.convert_model(str(onnx_path))
        xml_path = args.output / f"{name}_fp32.xml"
        ov.save_model(ov_model, str(xml_path), compress_to_fp16=False)
        def tensor_description(value):
            return {"name": value.name, "shape": [d.dim_value or d.dim_param for d in value.type.tensor_type.shape.dim],
                    "element_type": value.type.tensor_type.elem_type}
        record = {"name": name, "source": str(src.resolve()), "source_sha256": digest(src),
                  "input_shape": shape, "task": model.task, "classes": model.names,
                  "onnx": str(onnx_path.resolve()), "onnx_sha256": digest(onnx_path),
                  "openvino_xml": str(xml_path.resolve()), "openvino_xml_sha256": digest(xml_path),
                  "openvino_bin_sha256": digest(xml_path.with_suffix(".bin")),
                  "inputs": [tensor_description(x) for x in graph.graph.input],
                  "outputs": [tensor_description(x) for x in graph.graph.output],
                  "opset": 17, "precision": "fp32", "nms_in_graph": False, "dynamic": False,
                  "export_seconds": perf_counter()-start, "accuracy_status": "NOT_YET_COMPARED"}
        records.append(record)
        (args.output / "manifest.json").write_text(json.dumps({"models": records,
            "packages": {k: metadata.version(k) for k in ("torch", "ultralytics", "onnx", "openvino")},
            "baseline_summary": str(args.baseline.resolve()), "baseline_sha256": digest(args.baseline)},
            indent=2, allow_nan=False), encoding="utf-8")
        print(json.dumps(record), flush=True)


if __name__ == "__main__":
    main()
