"""CPU-only operator prescreen, deliberately not a trained quality benchmark."""
import argparse
import json
import os
from pathlib import Path
import time


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--nano", type=Path, required=True)
    parser.add_argument("--seg", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "ultralytics").mkdir()
    os.environ["YOLO_CONFIG_DIR"] = str((args.output / "ultralytics").resolve())
    os.environ["YOLO_AUTOINSTALL"] = "false"
    import numpy as np
    import onnxruntime as ort
    import torch
    import ultralytics
    from ultralytics import YOLO
    from ultralytics.nn.tasks import DetectionModel

    torch.set_num_threads(2)
    root = Path(__file__).resolve().parents[1]
    source = YOLO(str(args.nano))
    models = {}
    for stage, size, nc in [("locator", 320, 1), ("points", 256, 2)]:
        cfg = source.model.yaml if stage == "locator" else str(root / "configs/yolov8n-p2.yaml")
        model = DetectionModel(cfg, ch=3, nc=nc, verbose=False)
        wrapper = YOLO(str(args.nano))
        wrapper.model = model
        wrapper.ckpt = {}
        target = args.output / f"{stage}.pt"
        wrapper.save(str(target))
        models[stage] = (YOLO(str(target)), size)
    # Preserve the original custom segmentation weights by saving a separate copy.
    segmentation = YOLO(str(args.seg))
    segmentation.save(str(args.output / "segmentation.pt"))
    models["segmentation"] = (YOLO(str(args.output / "segmentation.pt")), 256)
    report = {"purpose": "STRUCTURE_OPERATOR_PRESCREEN_NOT_TRAINED_QUALITY_OR_END_TO_END_LATENCY",
              "device": "current_notebook_CPU", "batch": 1, "precision": "FP32",
              "ultralytics_version": ultralytics.__version__, "onnxruntime_version": ort.__version__,
              "excludes": ["image_decode", "crop", "letterbox", "NMS", "mask_raster", "pose"], "models": {}}
    for stage, (model, size) in models.items():
        path = model.export(format="onnx", imgsz=size, batch=1, dynamic=False,
                            simplify=False, opset=17, device="cpu", half=False)
        entry = {"input_size": size, "onnx": str(path),
                 "parameters": sum(p.numel() for p in model.model.parameters()), "threads": {}}
        for threads in [1, 2, 4]:
            options = ort.SessionOptions()
            options.intra_op_num_threads = threads
            options.inter_op_num_threads = 1
            session = ort.InferenceSession(str(path), sess_options=options,
                                           providers=["CPUExecutionProvider"])
            data = {session.get_inputs()[0].name: np.full((1, 3, size, size), .5, np.float32)}
            for _ in range(20):
                session.run(None, data)
            samples = []
            for _ in range(100):
                start = time.perf_counter_ns()
                session.run(None, data)
                samples.append((time.perf_counter_ns() - start) / 1e6)
            entry["threads"][str(threads)] = {"p50_ms": float(np.percentile(samples, 50)),
                                             "p95_ms": float(np.percentile(samples, 95)),
                                             "samples_ms": samples}
        report["models"][stage] = entry
        (args.output / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(json.dumps({"stage": stage, "threads": {t: {k: v for k, v in s.items() if k != "samples_ms"}
                                                     for t, s in entry["threads"].items()}}), flush=True)


if __name__ == "__main__":
    main()
