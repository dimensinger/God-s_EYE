#!/usr/bin/env python3
"""Alternating multi-pass CPU benchmark for frozen locator + n384 candidates."""
from __future__ import annotations
import argparse, json, time, sys
from pathlib import Path
import cv2, numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from tools.benchmark_aligned_roi_pipeline_cpu import compile_graph, invoke
from tools.evaluate_aligned_roi_pipeline_cpu import predict_boxes, predict_points, score, aggregate
from tools.evaluate_cube_cascade import ImageReader, percentiles

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest",type=Path,required=True); p.add_argument("--points-xml",type=Path,required=True)
    p.add_argument("--candidates",type=Path,required=True); p.add_argument("--output",type=Path,required=True)
    p.add_argument("--threads",type=int,default=4); p.add_argument("--passes",type=int,default=3); p.add_argument("--warmup",type=int,default=20)
    a=p.parse_args()
    if a.output.exists(): p.error("output must be new")
    specs=json.loads(a.candidates.read_text()); records=[json.loads(x) for x in a.manifest.read_text(encoding="utf-8").splitlines() if x.strip()]
    records=[x for x in records if x.get("split")=="development"]
    import openvino as ov
    cv2.setNumThreads(1); core=ov.Core(); _,point_req=compile_graph(core,a.points_xml,a.threads)
    locators={s["name"]:compile_graph(core,Path(s["xml"]),a.threads)[1] for s in specs}
    for _ in range(a.warmup):
        invoke(point_req,np.zeros((1,3,384,384),np.float32))
        for s in specs: invoke(locators[s["name"]],np.zeros((1,3,s["size"],s["size"]),np.float32))
    rows=[]; reader=ImageReader(a.manifest.parent)
    try:
        for run in range(a.passes):
            for index,record in enumerate(records):
                frame=reader.read(record); order=specs if (run+index)%2==0 else list(reversed(specs))
                for s in order:
                    t0=time.perf_counter(); boxes=predict_boxes(frame,locators[s["name"]],s["confidence"],s["nms_iou"],s["size"],s["format"]); t1=time.perf_counter()
                    points=predict_points(frame,boxes,point_req); t2=time.perf_counter()
                    rows.append({"pass":run+1,"sample_id":record["sample_id"],"candidate":s["name"],"roi_count":len(boxes),
                                 "locator_ms":(t1-t0)*1000,"pipeline_ms":(t2-t0)*1000,"metrics":score(record,points)})
                if (index+1)%100==0: print(json.dumps({"pass":run+1,"processed":index+1}),flush=True)
    finally: reader.close()
    report={"status":"COMPLETED","passes":a.passes,"frames_per_pass":len(records),"threads":a.threads,"candidates":{}}
    for s in specs:
        name=s["name"]; subset=[x for x in rows if x["candidate"]==name]
        by_pass=[]
        for run in range(1,a.passes+1):
            part=[x for x in subset if x["pass"]==run]
            by_pass.append({"pass":run,"locator_ms":percentiles([x["locator_ms"] for x in part]),"pipeline_ms":percentiles([x["pipeline_ms"] for x in part]),
                            "roi_count":percentiles([x["roi_count"] for x in part]),"points":aggregate([x["metrics"] for x in part])["combined"]})
        report["candidates"][name]={"config":s,"passes":by_pass,"all_passes":{"locator_ms":percentiles([x["locator_ms"] for x in subset]),
            "pipeline_ms":percentiles([x["pipeline_ms"] for x in subset])}}
    a.output.mkdir(parents=True); (a.output/"rows.jsonl").write_text("".join(json.dumps(x)+"\n" for x in rows),encoding="utf-8")
    (a.output/"summary.json").write_text(json.dumps(report,indent=2)+"\n",encoding="utf-8"); print(json.dumps(report,indent=2))
if __name__=="__main__": main()
