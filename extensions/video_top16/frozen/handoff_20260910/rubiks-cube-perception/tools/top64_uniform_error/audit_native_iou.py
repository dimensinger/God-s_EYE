"""Pre-freeze 32-candidate equivalence audit for the native-only evaluator."""
from __future__ import annotations
import argparse,time
from pathlib import Path
import numpy as np
from tools.a192_pose_iou_validation.white_top5 import prepare_gt,score_pose
from .contracts import write_json
from .generator_adapter import generate_scene_unfiltered
from .native_iou import prepare_native_gt,score_native

def main():
 ap=argparse.ArgumentParser();ap.add_argument("--output",type=Path,required=True);args=ap.parse_args()
 if args.output.exists():raise FileExistsError(args.output)
 args.output.mkdir(parents=True);records=[];start=time.perf_counter()
 # Four independent geometries include static/single/double turns as produced;
 # eight offsets span self, threshold-near, and clearly failing projections.
 deltas=(0.,.001,.003,.006,.012,.025,.05,.1)
 for scene_index in range(4):
  scene,_=generate_scene_unfiltered(scene_index,2026091800+scene_index);native_gt=prepare_native_gt(scene);old_gt=prepare_gt(scene)
  for j,delta in enumerate(deltas):
   c={"candidate_id":f"{scene_index}-{j}","rank":j+1,"rvec":scene.rvec_gt.ravel().tolist(),"tvec":(scene.tvec_gt+np.array([delta,0,0])).tolist(),"axis":scene.axis,"theta1_deg":scene.theta1_deg,"theta2_deg":scene.theta2_deg}
   new=score_native(scene,c,native_gt);old=score_pose(scene,c,old_gt);old_native=old.get("native",{})
   new_iou=[x["iou"] for x in new.get("pairs",[])];old_iou=[x["iou"] for x in old_native.get("pairs",[])]
   records.append({"scene":scene_index,"variant":j,"new_pass":new["pass"],"old_pass":old["pass"],"max_pair_iou_difference":max([abs(a-b) for a,b in zip(new_iou,old_iou)],default=0.)})
 mismatches=[r for r in records if r["new_pass"]!=r["old_pass"] or r["max_pair_iou_difference"]>1e-12]
 write_json(args.output/"audit.json",{"state":"PASS" if not mismatches else "FAIL","count":len(records),"mismatches":mismatches,"elapsed_ms":1000*(time.perf_counter()-start),"records":records})
 if mismatches:raise AssertionError(f"native evaluator mismatches: {len(mismatches)}")

if __name__=="__main__":main()
