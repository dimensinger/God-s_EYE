#!/usr/bin/env python3
"""Train the full-list one-class YOLOv8n locator at a fixed input size."""
from __future__ import annotations
import argparse, json, os
from pathlib import Path
import sys, time

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-root",type=Path,required=True); p.add_argument("--pretrained",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True); p.add_argument("--size",type=int,default=256)
    p.add_argument("--batch",type=int,default=128); p.add_argument("--workers",type=int,default=8)
    p.add_argument("--epochs",type=int,default=150); p.add_argument("--device",default="0"); p.add_argument("--smoke",action="store_true")
    p.add_argument("--execute",action="store_true"); args=p.parse_args()
    audit=json.loads((args.data_root.parent/"dataset_audit.json").read_text())
    if audit["source"]!={"train_records":21036,"train_unique":12759,"val_records":300,"val_unique":300}:
        p.error("source data counts differ")
    if not (args.data_root/"data.yaml").is_file() or not args.pretrained.is_file(): p.error("data/pretrained missing")
    if args.size!=256: p.error("this formal run is frozen at size256")
    os.environ.update({"YOLO_CONFIG_DIR":str((args.output.parent/"ultralytics_config").resolve()),"YOLO_AUTOINSTALL":"false","YOLO_OFFLINE":"true","WANDB_DISABLED":"true","COMET_MODE":"DISABLED"})
    from ultralytics import YOLO
    model=YOLO(str(args.pretrained),task="detect")
    parameters=sum(x.numel() for x in model.model.parameters())
    config={"data":str((args.data_root/"data.yaml").resolve()),"epochs":1 if args.smoke else args.epochs,
      "patience":20,"batch":16 if args.smoke else args.batch,"imgsz":args.size,"device":args.device,
      "workers":2 if args.smoke else args.workers,"project":str(args.output.parent.resolve()),"name":args.output.name,
      "exist_ok":False,"optimizer":"MuSGD","lr0":.01,"lrf":.01,"momentum":.9,"weight_decay":.001,
      "warmup_epochs":3.,"warmup_momentum":.8,"warmup_bias_lr":0.,"box":7.,"cls":1.,"dfl":2.,
      "cos_lr":True,"close_mosaic":10,"amp":True,"seed":20260913,"deterministic":True,"cache":False,
      "rect":False,"multi_scale":0.,"fliplr":0.,"flipud":0.,"hsv_h":.015,"hsv_s":.7,"hsv_v":.4,
      "degrees":0.,"translate":.1,"scale":.7,"shear":0.,"perspective":0.,"mosaic":1.,"mixup":0.,
      "cutmix":0.,"copy_paste":0.,"save":True,"save_period":1,"plots":True,"val":True,"verbose":True}
    review={"schema":"full-locator-training-v1","status":"READY_NOT_EXECUTED","parameters":parameters,"audit":audit["source"],"config":config}
    if not args.execute: print(json.dumps(review,indent=2)); return
    if args.output.exists(): p.error("output exists")
    args.output.parent.mkdir(parents=True,exist_ok=True); started=time.time()
    result=model.train(**config)
    final={**review,"status":"TRAINING_CALL_RETURNED","elapsed_seconds":time.time()-started,"results":getattr(result,"results_dict",{})}
    (args.output/"formal_run_manifest.json").write_text(json.dumps(final,indent=2,default=str)+"\n")
    print(json.dumps(final,indent=2,default=str),flush=True)

if __name__=="__main__": main()
