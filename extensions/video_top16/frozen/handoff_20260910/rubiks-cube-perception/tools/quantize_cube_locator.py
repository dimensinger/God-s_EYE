#!/usr/bin/env python3
"""Post-training INT8 quantization for a static-shape cube locator."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import platform
import sys
import time

import cv2
import numpy as np


def letterbox_tensor(path: Path, size: int = 320):
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise FileNotFoundError(path)
    h, w = image.shape[:2]
    scale = min(size / w, size / h)
    nw, nh = round(w * scale), round(h * scale)
    resized = cv2.resize(image, (nw, nh), interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR)
    canvas = np.full((size, size, 3), 114, np.uint8)
    left, top = (size - nw) // 2, (size - nh) // 2
    canvas[top:top + nh, left:left + nw] = resized
    return np.ascontiguousarray(canvas[:, :, ::-1].transpose(2, 0, 1)[None], dtype=np.float32) / 255.0


def benchmark(model_path: Path, threads: int, warmup: int, iterations: int, size: int):
    import openvino as ov
    core = ov.Core()
    compiled = core.compile_model(str(model_path), "CPU", {"INFERENCE_NUM_THREADS": threads, "NUM_STREAMS": 1})
    request = compiled.create_infer_request(); name = compiled.input(0).get_any_name()
    tensor = np.zeros((1, 3, size, size), np.float32)
    for _ in range(warmup): request.infer({name: tensor})
    samples=[]
    for _ in range(iterations):
        start=time.perf_counter(); request.infer({name:tensor}); samples.append((time.perf_counter()-start)*1000)
    return {"p50_ms":float(np.percentile(samples,50)),"p95_ms":float(np.percentile(samples,95)),"mean_ms":float(np.mean(samples)),"iterations":iterations}


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model",type=Path,required=True); parser.add_argument("--calibration-images",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True); parser.add_argument("--subset-size",type=int,default=256)
    parser.add_argument("--threads",type=int,default=4); parser.add_argument("--execute",action="store_true")
    args=parser.parse_args()
    images=sorted([x for x in args.calibration_images.iterdir() if x.suffix.lower() in {".jpg",".jpeg",".png"}])
    if len(images)<args.subset_size: parser.error(f"only {len(images)} calibration images")
    import openvino as ov
    model=ov.Core().read_model(str(args.model))
    shape=list(model.input(0).get_partial_shape().get_shape())
    if len(shape)!=4 or shape[0]!=1 or shape[1]!=3 or shape[2]!=shape[3]:
        parser.error(f"expected static square NCHW model, got {shape}")
    size=int(shape[2])
    review={"schema":"cube-locator-int8-ptq-v1","status":"READY_NOT_EXECUTED","source_model":str(args.model.resolve()),
            "calibration_directory":str(args.calibration_images.resolve()),"available_images":len(images),"subset_size":args.subset_size,
            "input":shape,"calibration_source":"training-only fixed subset"}
    if not args.execute: print(json.dumps(review,indent=2)); return
    if args.output.exists(): parser.error("output must be new")
    args.output.mkdir(parents=True)
    import nncf
    dataset=nncf.Dataset(images[:args.subset_size], lambda path: letterbox_tensor(path, size))
    started=time.time()
    quantized=nncf.quantize(model,dataset,subset_size=args.subset_size,
                            preset=nncf.QuantizationPreset.PERFORMANCE,
                            fast_bias_correction=True)
    output_model=args.output/"locator_int8.xml"; ov.save_model(quantized,str(output_model),compress_to_fp16=False)
    result={**review,"status":"COMPLETED","output_model":str(output_model.resolve()),"seconds":time.time()-started,
            "versions":{"nncf":nncf.__version__,"openvino":ov.__version__,"python":platform.python_version()},
            "benchmark":{"fp32":benchmark(args.model,args.threads,30,100,size),"int8":benchmark(output_model,args.threads,30,100,size)}}
    (args.output/"summary.json").write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")
    print(json.dumps(result,indent=2))

if __name__=="__main__": main()
