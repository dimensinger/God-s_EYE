"""Compare saved candidate judgments to the same-input R_work coverage reference."""
import json
from collections import Counter
from tools.pose_speedup_v02.coverage_tolerance import compare
from .phase00 import RUN
from .phase01 import OUT as A0,write

OUT=RUN/"phase03"

def read(path):return json.loads(path.read_text(encoding="utf-8"))

def main():
    variants={"A0":A0/"judgments/A0",
              "B2":OUT/"B2/judgments",
              "B3":OUT/"B3/judgments",
              "B4":OUT/"B4/judgments",
              "C0":RUN/"phase04/C0/judgments",
              "C1":RUN/"phase04/C1/judgments"}
    for variant,folder in variants.items():
        if not all((folder/f"{i:04d}.json").is_file() for i in range(64)):
            continue
        rows=[]
        for i in range(64):
            reference=read(OUT/"R_work_dev64/judgments"/f"{i:04d}.json")
            actual=read(folder/f"{i:04d}.json")
            if reference["frame_key"]!=actual["frame_key"]:
                raise RuntimeError("Relative comparison frame mismatch")
            new=dict(frame_key=actual["frame_key"],candidates=actual["candidate_judgments"])
            result={"top16":compare(reference,new,execution_ok=not(reference["error"] or actual["error"])),
                    "top1":compare(reference,new,top1=True,execution_ok=not(reference["error"] or actual["error"]))}
            rows.append(dict(frame_index=i,frame_key=actual["frame_key"],variant=variant,**result))
        output=(RUN/"phase04"/variant if variant.startswith("C") else OUT/variant)
        write(output/"relative_R_work.json",dict(frames=64,
              top16_reasons=dict(Counter(x["top16"]["reason"] for x in rows)),
              top1_reasons=dict(Counter(x["top1"]["reason"] for x in rows)),
              top16_unacceptable=[x["frame_key"] for x in rows if x["top16"]["acceptable"] is False],
              top1_unacceptable=[x["frame_key"] for x in rows if x["top1"]["acceptable"] is False],
              top16_unresolved=[x["frame_key"] for x in rows if x["top16"]["acceptable"] is None],
              rows=rows))

if __name__=="__main__":main()
