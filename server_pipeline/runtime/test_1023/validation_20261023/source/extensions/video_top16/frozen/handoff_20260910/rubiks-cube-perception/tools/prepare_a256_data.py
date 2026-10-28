#!/usr/bin/env python3
"""Rebuild the frozen point ROI lists at 256px directly from source HD images."""
from __future__ import annotations
import argparse, json, sys
from pathlib import Path
import cv2
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from tools.prepare_locator_a192_data import safe_crop

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source",type=Path,required=True); p.add_argument("--output",type=Path,required=True)
    p.add_argument("--execute",action="store_true"); a=p.parse_args()
    counts={}
    for split in ("train","val"):
        records=[x.strip() for x in (a.source/f"{split}.txt").read_text().splitlines() if x.strip()]
        rows=[json.loads(x) for x in (a.source/f"{split}_metadata.jsonl").read_text().splitlines() if x.strip()]
        counts[split]={"records":len(records),"unique":len(rows)}
    if not a.execute: print(json.dumps({"status":"READY_NOT_EXECUTED","counts":counts},indent=2)); return
    if a.output.exists(): p.error("output must be new")
    for split in ("train","val"):
        image_dir=a.output/"images"/split; label_dir=a.output/"labels"/split
        image_dir.mkdir(parents=True); label_dir.mkdir(parents=True)
        source_rows=[json.loads(x) for x in (a.source/f"{split}_metadata.jsonl").read_text().splitlines() if x.strip()]
        old_to_new={}; new_rows=[]
        for i,row in enumerate(source_rows):
            image=cv2.imread(row["source_image"],cv2.IMREAD_COLOR)
            if image is None: raise FileNotFoundError(row["source_image"])
            resized=cv2.resize(safe_crop(image,row["crop_xyxy_unclipped"]),(256,256),interpolation=cv2.INTER_AREA)
            target=image_dir/f"{split}_{i:06d}.jpg"; label=label_dir/f"{split}_{i:06d}.txt"
            if not cv2.imwrite(str(target),resized,[cv2.IMWRITE_JPEG_QUALITY,95]): raise OSError(target)
            label.write_text(Path(row["label"]).read_text(),encoding="utf-8")
            old_to_new[row["image"]]=str(target.resolve())
            new_rows.append({**row,"image":str(target.resolve()),"label":str(label.resolve()),"input_size":256})
        old_records=[x.strip() for x in (a.source/f"{split}.txt").read_text().splitlines() if x.strip()]
        (a.output/f"{split}.txt").write_text("\n".join(old_to_new[x] for x in old_records)+"\n",encoding="utf-8")
        with (a.output/f"{split}_metadata.jsonl").open("w",encoding="utf-8") as f:
            for row in new_rows: f.write(json.dumps(row)+"\n")
    (a.output/"audit.json").write_text(json.dumps({"status":"COMPLETED","source":str(a.source),"counts":counts},indent=2)+"\n")
    print(json.dumps({"status":"COMPLETED","counts":counts},indent=2))
if __name__=="__main__": main()
