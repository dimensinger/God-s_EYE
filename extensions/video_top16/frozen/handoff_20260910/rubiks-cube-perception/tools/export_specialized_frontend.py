#!/usr/bin/env python3
"""Export A192/A256 or L192 checkpoints to static ONNX and OpenVINO FP32."""
from __future__ import annotations
import argparse, hashlib, json, time, sys
from pathlib import Path
import numpy as np
import torch
import openvino as ov
import onnx
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from training.specialized_frontend import A192, L192, parameter_count

def digest(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--task",choices=("points","locator"),required=True); p.add_argument("--checkpoint",type=Path,required=True)
    p.add_argument("--input-size",type=int,choices=(192,256),required=True); p.add_argument("--output",type=Path,required=True)
    p.add_argument("--execute",action="store_true"); a=p.parse_args()
    if not a.checkpoint.is_file(): p.error("checkpoint missing")
    if a.task=="locator" and a.input_size!=192: p.error("locator is fixed at 192")
    review={"status":"READY_NOT_EXECUTED","task":a.task,"input_size":a.input_size,"checkpoint":str(a.checkpoint.resolve())}
    if not a.execute: print(json.dumps(review,indent=2)); return
    if a.output.exists(): p.error("output must be new")
    a.output.mkdir(parents=True)
    model=A192() if a.task=="points" else L192()
    # Checkpoints retain argparse Path values; allow their Linux PosixPath
    # pickle to load on the Windows deployment host.
    import pathlib
    original_posix_path=pathlib.PosixPath; pathlib.PosixPath=pathlib.WindowsPath
    try: saved=torch.load(a.checkpoint,map_location="cpu",weights_only=False)
    finally: pathlib.PosixPath=original_posix_path
    model.load_state_dict(saved["model"]); model.eval()
    example=torch.rand(1,3,a.input_size,a.input_size)
    names=["heatmap","offset"] if a.task=="points" else ["heatmap","offset","size"]
    graph=a.output/f"{a.task}.onnx"
    torch.onnx.export(model,example,graph,input_names=["image"],output_names=names,opset_version=17,dynamo=False)
    onnx.checker.check_model(onnx.load(graph))
    ov_model=ov.convert_model(str(graph)); xml=a.output/f"{a.task}_fp32.xml"; ov.save_model(ov_model,str(xml),compress_to_fp16=False)
    with torch.inference_mode(): reference=[x.numpy() for x in model(example)]
    core=ov.Core(); parity=[]; timings=[]
    for threads in (1,2,4):
        compiled=core.compile_model(str(xml),"CPU",{"PERFORMANCE_HINT":"LATENCY","NUM_STREAMS":1,"INFERENCE_NUM_THREADS":threads,"INFERENCE_PRECISION_HINT":"f32"})
        req=compiled.create_infer_request(); req.infer({0:example.numpy()},share_inputs=True)
        actual=[req.get_output_tensor(i).data.copy() for i in range(len(names))]
        errors=[float(np.max(np.abs(x-y))) for x,y in zip(reference,actual)]; parity.append({"threads":threads,"max_abs":errors})
        for _ in range(20): req.infer({0:example.numpy()},share_inputs=True)
        samples=[]
        for _ in range(100):
            t=time.perf_counter(); req.infer({0:example.numpy()},share_inputs=True); samples.append((time.perf_counter()-t)*1000)
        timings.append({"threads":threads,"p50_ms":float(np.percentile(samples,50)),"p95_ms":float(np.percentile(samples,95))})
    passed=max(x for row in parity for x in row["max_abs"]) < 1e-4
    result={**review,"status":"EXPORT_PARITY_PASS" if passed else "EXPORT_PARITY_FAIL","parameters":parameter_count(model),
            "checkpoint_epoch":saved.get("epoch"),"checkpoint_metrics":saved.get("metrics"),"onnx":str(graph.resolve()),
            "openvino_xml":str(xml.resolve()),"checkpoint_sha256":digest(a.checkpoint),"xml_sha256":digest(xml),
            "outputs":names,"parity":parity,"timings":timings}
    (a.output/"manifest.json").write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8"); print(json.dumps(result,indent=2))
    if not passed: raise RuntimeError("export parity failed")
if __name__=="__main__": main()
