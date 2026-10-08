#!/usr/bin/env python3
"""Review or run one aligned ROI P2 training experiment."""
from __future__ import annotations
import argparse
import json
import os
from pathlib import Path
import sys
from time import time

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--variant",choices=("m","n"),required=True)
    p.add_argument("--dataset-root",type=Path,required=True)
    p.add_argument("--model-yaml",type=Path,required=True)
    p.add_argument("--pretrained",type=Path,required=True)
    p.add_argument("--output-root",type=Path,required=True)
    p.add_argument("--execute",action="store_true")
    p.add_argument("--smoke",action="store_true")
    args=p.parse_args()
    manifest=json.loads((args.dataset_root/"dataset_manifest.json").read_text())
    if manifest.get("schema")!="aligned-roi-dataset-v1" or manifest.get("crop_scale")!=1.2 or manifest.get("output_size")!=384:
        p.error("requires frozen aligned ROI scale1.20 size384 dataset")
    if manifest["source_unique_counts"]!={"train":12759,"val":300}:
        p.error("source counts differ from audited original dataset")
    for name in ("data.yaml","train.txt","val.txt","roi_manifest.jsonl"):
        if not (args.dataset_root/name).is_file():
            p.error(f"missing dataset file: {name}")
    if not args.model_yaml.is_file() or not args.pretrained.is_file():
        p.error("model yaml or pretrained checkpoint missing")
    run_name=f"{args.variant}_{'smoke' if args.smoke else 'full'}"
    run_dir=args.output_root/run_name
    if run_dir.exists():
        p.error(f"run exists: {run_dir}")
    config_home=args.output_root/"ultralytics_config"
    config_home.mkdir(parents=True,exist_ok=True)
    os.environ.update({"YOLO_CONFIG_DIR":str(config_home),"YOLO_AUTOINSTALL":"false","YOLO_OFFLINE":"true","WANDB_DISABLED":"true","COMET_MODE":"DISABLED"})
    import torch
    import ultralytics
    from ultralytics import YOLO
    if not torch.cuda.is_available():
        p.error("CUDA unavailable")
    model=YOLO(str(args.model_yaml),task="detect").load(str(args.pretrained))
    expected={"m":25052620,"n":2926956}
    parameters=sum(x.numel() for x in model.model.parameters())
    if parameters!=expected[args.variant]:
        p.error(f"unexpected {args.variant} parameter count: {parameters}")
    train_args={
      "data":str((args.dataset_root/"data.yaml").resolve()),"epochs":1 if args.smoke else 150,
      "patience":20,"batch":16 if args.smoke else 48,"imgsz":384,"device":"0","workers":2 if args.smoke else 8,
      "project":str(args.output_root.resolve()),"name":run_name,"exist_ok":False,"optimizer":"MuSGD",
      "lr0":0.01,"lrf":0.01,"momentum":0.9,"weight_decay":0.001,"warmup_epochs":3.0,
      "warmup_momentum":0.8,"warmup_bias_lr":0.0,"box":7.0,"cls":1.0,"dfl":2.0,
      "cos_lr":True,"close_mosaic":10,"amp":True,"seed":20260912,"deterministic":True,
      "cache":False,"rect":False,"multi_scale":0.0,"fliplr":0.0,"flipud":0.0,
      "hsv_h":0.015,"hsv_s":0.7,"hsv_v":0.4,"degrees":0.0,"translate":0.1,
      "scale":0.7,"shear":0.0,"perspective":0.0,"mosaic":1.0,"mixup":0.0,
      "cutmix":0.0,"copy_paste":0.3,"save":True,"save_period":1 if not args.smoke else -1,
      "plots":True,"val":True,"verbose":True,"pretrained":False,"resume":False,
    }
    review={"schema":"aligned-roi-point-training-launch-v1","status":"LAUNCHING" if args.execute else "READY_NOT_LAUNCHED",
      "variant":args.variant,"smoke":args.smoke,"dataset_manifest":manifest,"model_yaml":str(args.model_yaml.resolve()),
      "pretrained":str(args.pretrained.resolve()),"parameters":parameters,"strides":[float(x) for x in model.model.stride],
      "names":model.names,"training_args":train_args,"environment":{"python":sys.version,"torch":torch.__version__,"ultralytics":ultralytics.__version__},
      "selection_note":"framework checkpoints retained each epoch; custom original-pixel F1 selection runs post-training"}
    args.output_root.mkdir(parents=True,exist_ok=True)
    (args.output_root/f"{run_name}_launch.json").write_text(json.dumps(review,indent=2)+"\n")
    print(json.dumps(review,indent=2),flush=True)
    if not args.execute:return
    started=time()
    try:
        result=model.train(**train_args)
        final={**review,"status":"TRAINING_CALL_RETURNED","elapsed_seconds":time()-started,
          "results":getattr(result,"results_dict",{})}
        (run_dir/"aligned_run_manifest.json").write_text(json.dumps(final,indent=2,default=str)+"\n")
    except BaseException as exc:
        failure={"status":"FAILED","error":repr(exc),"elapsed_seconds":time()-started}
        run_dir.mkdir(parents=True,exist_ok=True)
        (run_dir/"failure.json").write_text(json.dumps(failure,indent=2)+"\n")
        raise

if __name__=="__main__":
    main()
