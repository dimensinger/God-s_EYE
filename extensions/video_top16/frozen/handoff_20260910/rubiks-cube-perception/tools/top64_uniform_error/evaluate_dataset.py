from __future__ import annotations
import argparse,json,time,traceback
from pathlib import Path
import numpy as np
from .contracts import append_jsonl,write_json
from .generator_adapter import scene_from_gt
from .fast_geometry import score_candidates,select_for_iou
from .native_iou import prepare_native_gt,score_native

def main():
 ap=argparse.ArgumentParser();ap.add_argument("--predictions",type=Path,required=True);ap.add_argument("--gt",type=Path,required=True);ap.add_argument("--config",type=Path);ap.add_argument("--iou-budget",type=int,default=None);ap.add_argument("--audit-fraction",type=float,default=None);ap.add_argument("--audit-seed",type=int,default=None);ap.add_argument("--output",type=Path,required=True);args=ap.parse_args()
 # Frozen evaluator contract. Defaults equal the prior hardcoded values; a
 # --config file overrides them, and an explicit CLI flag overrides the config.
 cfg={"iou_budget":4,"audit_fraction":0.1,"audit_seed":2026091700}
 if args.config:cfg.update({k:v for k,v in json.loads(args.config.read_text(encoding="utf-8")).items() if k in cfg})
 for k in ("iou_budget","audit_fraction","audit_seed"):
  if getattr(args,k) is not None:cfg[k]=getattr(args,k)
 if args.output.exists():raise FileExistsError(args.output)
 if not 0<=cfg["iou_budget"]<=4 or not 0<=cfg["audit_fraction"]<=1:raise ValueError("invalid evaluation budget")
 args.output.mkdir(parents=True);pred={x["frame_key"]:x for x in map(json.loads,args.predictions.read_text().splitlines())};all_hidden=[json.loads(x) for x in args.gt.read_text().splitlines()];hidden=[x for x in all_hidden if x["frame_key"] in pred]
 if len(hidden)!=len(pred):raise ValueError("prediction keys are not a subset of hidden GT keys")
 rng=np.random.default_rng(cfg["audit_seed"]);audit=set(rng.choice(len(hidden),size=round(len(hidden)*cfg["audit_fraction"]),replace=False).tolist())
 rows=[];calls=0
 try:
  with (args.output/"rows.jsonl").open("x",encoding="utf-8") as stream:
   for index,item in enumerate(hidden):
    start=time.perf_counter();p=pred[item["frame_key"]];scene=scene_from_gt(item["scene"])
    proxy_start=time.perf_counter();scores,status=score_candidates(scene,p["candidates"]);chosen=select_for_iou(scores,cfg["iou_budget"]);proxy_ms=1000*(time.perf_counter()-proxy_start)
    extra=[]
    if index in audit:
     ordered=sorted(scores,key=lambda x:(x["boundary_score"],x["center_key"],x["rank"]));extra=[x["candidate_id"] for x in ordered if x["candidate_id"] not in chosen][:2]
     remaining=[x["candidate_id"] for x in scores if x["candidate_id"] not in chosen+extra]
     if remaining:extra.extend(list(rng.choice(remaining,size=min(2,len(remaining)),replace=False)))
    candidate_by_id={x["candidate_id"]:x for x in p["candidates"]};prepared=prepare_native_gt(scene);checked=[];main_hit=False;audit_hit=False;iou_start=time.perf_counter()
    if status!="NO_EVALUABLE_GT":
     for cid in chosen+extra:
      score=score_native(scene,candidate_by_id[cid],prepared);calls+=1;checked.append({"candidate_id":cid,"rank":candidate_by_id[cid]["rank"],"scope":"main" if cid in chosen else "audit","score":score})
      if score["pass"]:
       if cid in chosen:main_hit=True
       else:audit_hit=True
       break
    state="NO_EVALUABLE_GT" if status=="NO_EVALUABLE_GT" else ("VERIFIED_HIT" if main_hit else "UNVERIFIED")
    row={"frame_key":item["frame_key"],"condition":item["condition"],"state":state,"audit_new_hit":audit_hit and not main_hit,"evaluation_priority":chosen,"checked":checked,"proxy_scores":scores,"timings":{"proxy_ms":proxy_ms,"iou_ms":1000*(time.perf_counter()-iou_start),"total_ms":1000*(time.perf_counter()-start)}}
    rows.append(row);append_jsonl(stream,row);write_json(args.output/"status.json",{"state":"RUNNING","completed":len(rows),"iou_calls":calls})
  summary={}
  for condition in sorted({x["condition"] for x in rows}):
   g=[x for x in rows if x["condition"]==condition];summary[condition]={"n":len(g),"verified_hit":sum(x["state"]=="VERIFIED_HIT" for x in g),"unverified":sum(x["state"]=="UNVERIFIED" for x in g),"no_evaluable_gt":sum(x["state"]=="NO_EVALUABLE_GT" for x in g),"audit_new_hit":sum(x["audit_new_hit"] for x in g)}
  write_json(args.output/"summary.json",{"by_condition":summary,"iou_calls":calls,"evaluator_config":cfg});write_json(args.output/"status.json",{"state":"COMPLETE","completed":len(rows),"iou_calls":calls})
 except BaseException as error:write_json(args.output/"status.json",{"state":"FAILED","completed":len(rows),"error":str(error),"traceback":traceback.format_exc()});raise

if __name__=="__main__":main()
