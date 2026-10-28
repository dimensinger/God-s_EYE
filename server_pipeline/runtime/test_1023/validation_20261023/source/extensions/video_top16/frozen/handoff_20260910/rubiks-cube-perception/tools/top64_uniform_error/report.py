from __future__ import annotations
import argparse,json,math
from pathlib import Path
import numpy as np
from .contracts import write_json

def wilson(success,n,z=1.959963984540054):
 if not n:return [None,None]
 p=success/n;d=1+z*z/n;c=(p+z*z/(2*n))/d;h=z*math.sqrt(p*(1-p)/n+z*z/(4*n*n))/d
 return [c-h,c+h]

def summarize(predictions,evaluation,expected_candidates=16):
 pred=[json.loads(x) for x in Path(predictions).read_text().splitlines()];ev=[json.loads(x) for x in Path(evaluation).read_text().splitlines()]
 by={}
 for condition in sorted({x["condition"] for x in ev}):
  g=[x for x in ev if x["condition"]==condition];n=len(g);hit=sum(x["state"]=="VERIFIED_HIT" for x in g)
  by[condition]={"n":n,"verified_hit":hit,"verified_rate":hit/n if n else None,"wilson95":wilson(hit,n),"unverified":sum(x["state"]=="UNVERIFIED" for x in g),"no_evaluable_gt":sum(x["state"]=="NO_EVALUABLE_GT" for x in g),"audit_new_hit":sum(x["audit_new_hit"] for x in g)}
 # A frame may legally carry fewer than ``expected_candidates``: since the
 # 2026-09-17 contract a frame with too few *legal* states reports empty slots
 # instead of back-filling with illegal ones, so the short count is reported
 # rather than treated as a failure.
 counts=[len(x.get("candidates",[])) for x in pred]
 values=[x["timings"]["total_ms"] for x in pred if x.get("timings") and x.get("status")!="INPUT_ERROR"]
 sources={}
 for row in pred:
  for candidate in row.get("candidates",[]):sources[candidate["source"]]=sources.get(candidate["source"],0)+1
 return {"rows":len(pred),"expected_candidates":expected_candidates,"full_candidate_responses":sum(c==expected_candidates for c in counts),"short_candidate_responses":sum(c<expected_candidates for c in counts),"empty_slots_total":sum(max(0,expected_candidates-c) for c in counts),"input_errors":sum(x["status"]=="INPUT_ERROR" for x in pred),"solver_ms_p50_p95_max":np.quantile(values,[.5,.95,1]).tolist() if values else [],"sources":sources,"by_condition":by}

def main():
 ap=argparse.ArgumentParser();ap.add_argument("--predictions",type=Path,required=True);ap.add_argument("--evaluation",type=Path,required=True);ap.add_argument("--output",type=Path,required=True);ap.add_argument("--expected-candidates",type=int,default=16,help="candidate slots per frame promised by the frozen config (final_limit)");args=ap.parse_args();s=summarize(args.predictions,args.evaluation,args.expected_candidates)
 write_json(args.output.with_suffix(".json"),s)
 lines=[f"# Uniform {s['expected_candidates']}-candidate run report","",f"Rows: {s['rows']}; full {s['expected_candidates']}-candidate responses: {s['full_candidate_responses']}; short responses (empty slots): {s['short_candidate_responses']}; input errors: {s['input_errors']}.","",f"Solver p50/p95/max ms: {s['solver_ms_p50_p95_max']}","","| condition | verified/n | lower-bound rate | unverified | Wilson 95% |","|---|---:|---:|---:|---:|"]
 for k,v in s["by_condition"].items():lines.append(f"| {k} | {v['verified_hit']}/{v['n']} | {v['verified_rate']:.4f} | {v['unverified']} | {v['wilson95'][0]:.4f}–{v['wilson95'][1]:.4f} |")
 lines.extend(["",f"UNVERIFIED means the fixed IoU budget did not prove a hit; it does not prove all {s['expected_candidates']} candidates wrong."])
 args.output.with_suffix(".md").write_text("\n".join(lines)+"\n",encoding="utf-8")

if __name__=="__main__":main()
