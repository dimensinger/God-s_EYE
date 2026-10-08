from __future__ import annotations
import argparse, json
from collections import defaultdict
from pathlib import Path


def rows(path):
    return [json.loads(x) for x in Path(path).read_text(encoding="utf-8").splitlines() if x.strip()]


def main():
    ap=argparse.ArgumentParser(); ap.add_argument("--trace",required=True); ap.add_argument("--output",required=True)
    a=ap.parse_args()
    grouped=defaultdict(dict)
    for r in rows(Path(a.trace)/"S6_final_selection.jsonl"):
        if "candidate_id" not in r or not r.get("in_legal_pool",False): continue
        key=r["frame_key"].split("::roi")[0]
        c={"candidate_id":r["candidate_id"],"rvec":r["rvec"],"tvec":r["tvec"],"axis":"z",
           "theta1_deg":r["theta1_deg"],"theta2_deg":r["theta2_deg"],
           "source":r.get("source"),"observation_support":r.get("support_total",0),
           "point_cost":r.get("point_cost",1e12),"proposal_stage":r.get("source"),
           "function_evaluations":r.get("nfev",0)}
        grouped[key].setdefault(c["candidate_id"],c)
    out=[]; counts=[]
    for key in sorted(grouped):
        cs=list(grouped[key].values())
        cs.sort(key=lambda x:(-int(x["observation_support"]),float(x["point_cost"]),str(x["candidate_id"])))
        for rank,c in enumerate(cs,1): c["rank"]=rank
        out.append({"frame_key":key,"candidates":cs,"status":"OK"})
        counts.append(len(cs))
    op=Path(a.output); op.parent.mkdir(parents=True,exist_ok=True)
    with op.open("w",encoding="utf-8",newline="\n") as f:
        for r in out:f.write(json.dumps(r,allow_nan=False)+"\n")
    print(json.dumps({"frames":len(out),"min":min(counts) if counts else 0,
                      "max":max(counts) if counts else 0,
                      "mean":sum(counts)/len(counts) if counts else 0}))


if __name__=="__main__": main()
