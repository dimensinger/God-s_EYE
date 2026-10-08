#!/usr/bin/env python3
"""Verify coordinate and multi-peak contracts used by the accelerated frontend."""
from __future__ import annotations
import argparse, json, sys
from pathlib import Path
import numpy as np, torch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from tools.benchmark_aligned_roi_pipeline_cpu import restore_boxes
from training.specialized_frontend import gaussian_targets, decode_points

def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument("--output",type=Path,required=True); a=p.parse_args()
    checks=[]
    for hw,size in [((1080,1920),320),((1080,1920),256),((720,1280),192),((1921,1081),256)]:
        h,w=hw; gain=min(size/h,size/w); nw,nh=round(w*gain),round(h*gain); left=round((size-nw)/2-.1); top=round((size-nh)/2-.1)
        original=np.array([[0,0,w,h],[.13*w,.17*h,.81*w,.88*h]],np.float64)
        encoded=original.copy(); encoded[:,[0,2]]=encoded[:,[0,2]]*gain+left; encoded[:,[1,3]]=encoded[:,[1,3]]*gain+top
        restored=restore_boxes(encoded,(gain,left,top),hw); error=float(np.abs(restored-original).max())
        checks.append({"name":f"letterbox_{h}x{w}_{size}","error_px":error,"passed":bool(error<.05)})
    points=np.array([[.001,.001],[.1234,.2345],[.6789,.7891],[.998,.998]],np.float32); classes=np.array([0,0,1,1])
    heat,off,mask,collisions=gaussian_targets(points,classes,96,2)
    hlog=torch.where(heat.eq(1),torch.tensor(20.),torch.tensor(-20.)).unsqueeze(0); olog=torch.logit(off.clamp(1e-6,1-1e-6)).unsqueeze(0)
    decoded=decode_points(hlog,olog,.5); recovered=np.array([decoded[0][1][:2],decoded[0][0][:2],decoded[1][0][:2],decoded[1][1][:2]])
    # Match instead of depending on peak score ordering.
    max_error=0.0
    for cls in (0,1):
        gt=points[classes==cls]; pred=np.array([x[:2] for x in decoded[cls]])
        max_error=max(max_error,max(min(np.linalg.norm(g-q) for q in pred) for g in gt))
    checks.append({"name":"multi_peak_boundary_and_two_classes","normalized_error":float(max_error),"passed":bool(max_error<1e-6)})
    _,_,empty_mask,empty_collisions=gaussian_targets(np.empty((0,2)),np.empty((0,),np.int64),96,2)
    checks.append({"name":"empty_frame","mask_sum":int(empty_mask.sum()),"collisions":empty_collisions,"passed":bool(not empty_mask.any() and empty_collisions==0)})
    _,_,_,same_collision=gaussian_targets(np.array([[.1,.1],[.1001,.1001]]),np.array([0,0]),96,2)
    _,_,_,cross_collision=gaussian_targets(np.array([[.1,.1],[.1,.1]]),np.array([0,1]),96,2)
    checks.append({"name":"collision_semantics","same_class":same_collision,"cross_class":cross_collision,"passed":same_collision==1 and cross_collision==0})
    result={"status":"PASS" if all(x["passed"] for x in checks) else "FAIL","checks":checks,"strict_coordinate_limit_px":.05}
    a.output.parent.mkdir(parents=True,exist_ok=True); a.output.write_text(json.dumps(result,indent=2)+"\n"); print(json.dumps(result,indent=2))
    if result["status"]!="PASS": raise RuntimeError("geometry contract failed")
if __name__=="__main__": main()
