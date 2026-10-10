from __future__ import annotations
import argparse,json,platform,sys,time,traceback,hashlib
from pathlib import Path
from .contracts import append_jsonl,write_json
from .solver import solve_observation

def main():
 ap=argparse.ArgumentParser();ap.add_argument("--input",type=Path,required=True);ap.add_argument("--config",type=Path,required=True);ap.add_argument("--output",type=Path,required=True);ap.add_argument("--limit",type=int);ap.add_argument("--offset",type=int,default=0);ap.add_argument("--stride",type=int,default=1);ap.add_argument("--resume",action="store_true");args=ap.parse_args()
 cfg=json.loads(args.config.read_text(encoding="utf-8")); records=[json.loads(x) for x in args.input.read_text(encoding="utf-8").splitlines() if x.strip()]
 if args.offset<0 or args.stride<=0:raise ValueError("invalid offset/stride")
 records=records[args.offset::args.stride]
 if args.limit is not None:records=records[:args.limit]
 source_root=Path(__file__).resolve().parent
 source_versions={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(source_root.glob("*.py"))}
 contract={"input":str(args.input.resolve()),"config":cfg,"row_count":len(records),"offset":args.offset,"stride":args.stride,"schema":"top64-uniform-v1","source_versions":source_versions}
 if args.output.exists() and not args.resume:raise FileExistsError(args.output)
 args.output.mkdir(parents=True,exist_ok=True)
 contract_path=args.output/"run_contract.json"; rows_path=args.output/"predictions.jsonl"
 if args.resume:
  if json.loads(contract_path.read_text())!=contract:raise RuntimeError("incompatible resume contract")
  old=[json.loads(x) for x in rows_path.read_text().splitlines() if x.strip()] if rows_path.exists() else []
 else:
  write_json(contract_path,contract);write_json(args.output/"preflight.json",{"python":sys.version,"platform":platform.platform(),"state":"READY"});old=[]
 done={x["frame_key"] for x in old};mode="a" if rows_path.exists() else "x";completed=len(old)
 try:
  with rows_path.open(mode,encoding="utf-8") as stream:
   for record in records:
    if record["frame_key"] in done:continue
    started=time.perf_counter()
    try: result=solve_observation(record,cfg); row={"frame_key":record["frame_key"],**result}
    except Exception as error: row={"frame_key":record.get("frame_key"),"status":"INPUT_ERROR","error":str(error),"traceback":traceback.format_exc(),"candidates":[],"timings":{"total_ms":1000*(time.perf_counter()-started)}}
    append_jsonl(stream,row);completed+=1;write_json(args.output/"status.json",{"state":"RUNNING","completed":completed,"last_frame":row["frame_key"]})
    print(json.dumps({"completed":completed,"status":row["status"],"candidates":len(row["candidates"]),"ms":row["timings"]["total_ms"]}),flush=True)
  write_json(args.output/"status.json",{"state":"COMPLETE","completed":completed})
 except BaseException as error:
  write_json(args.output/"status.json",{"state":"FAILED","completed":completed,"error":str(error),"traceback":traceback.format_exc()});raise

if __name__=="__main__":main()
