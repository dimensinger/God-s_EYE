import os,sys,time,json
from pathlib import Path
os.sched_setaffinity(0,sorted(os.sched_getaffinity(0))[:8])
for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:os.environ[k]='8'
D=Path(__file__).resolve().parent;T=D.parent;B=T/'v3_20261024_13p24';R=T/'v3r2_20261024_13p24';S=T/'validation_20261023/source';sys.path[:0]=[str(R),str(B),str(S),str(S/'extensions/latest/tools')]
import numpy as np
from dataclasses import fields,replace
from core.temporal.beam_core import noise_tolerant_search as ns
from core.temporal.engine.cube_state import CubeStateEngine
from core.pipeline.diagnostics import serializable
from experiment_1024_support import run_fresh_search
name=sys.argv[1];reverse=name=='reverse' or name.startswith('reverse_');rows_path=Path(sys.argv[2]) if len(sys.argv)>2 else B/'full_run/frame_timings.jsonl'
rows=[json.loads(x) for x in rows_path.read_text().splitlines()];O=D/name;O.mkdir(exist_ok=False)
cfg=json.loads((B/'search_config.json').read_text());config=ns.NoiseSearchConfig(**{k:v for k,v in cfg.items() if k in {f.name for f in fields(ns.NoiseSearchConfig)}})
config=replace(config,beam_width=int(sys.argv[3]))
scramble=(B/'scramble.txt').read_text().strip();target=ns.scramble_to_s0(scramble);solved=np.asarray(CubeStateEngine.solved().get_all_facelets(),dtype=np.uint8)
if reverse:
 maxf=max(r['frame_id'] for r in rows);maxt=max(r['timestamp_s'] for r in rows)
 rows=sorted(rows,key=lambda r:r['frame_id'],reverse=True)
 for r in rows:r['original_frame']=r['frame_id'];r['frame_id']=maxf-r['frame_id'];r['timestamp_s']=maxt-r['timestamp_s']
from complete_actions import load
tables=load(physical=True);start=time.perf_counter()
with (O/'progress.jsonl').open('w') as f:
 def progress(r):f.write(json.dumps(r)+'\n');f.flush()
 result=run_fresh_search(rows,'' if reverse else scramble,0,tables,config,progress)
seconds=time.perf_counter()-start;best=result['candidates'][0];state=ns.replay_moves(solved if reverse else target,best['path']);assert np.array_equal(state,best['colors'])
if reverse:
 def inv(m):return m if m.endswith('2') else m[:-1] if m.endswith("'") else m+"'"
 path=[inv(m) for m in best['path'][::-1]];final=ns.replay_moves(target,path)
 for q in best['trace']:q['original_frame']=maxf-q['frame'];q['original_from_frame']=maxf-q['from_frame']
else:path=best['path'];final=state
matches=[int(np.sum(c['colors']==(target if reverse else solved))) for c in result['candidates']]
summary=dict(beam_width=config.beam_width,name=name,reverse=reverse,solved_facelets=int(np.sum(final==solved)),matched_start=int(np.sum(state==target)) if reverse else None,score=best['score'],moves=len(path),search_seconds=seconds,endpoint_reranking=False,reverse_known_solved_endpoint=reverse,forward_moves=path,diagnostic_final_beam_best_match=max(matches),diagnostic_solved_rank=next((i for i,m in enumerate(matches) if m==54),None))
result['candidates']=result['candidates'][:1];(O/'result.json').write_text(json.dumps(serializable(result)));(O/'summary.json').write_text(json.dumps(summary,indent=2));print(json.dumps(summary),flush=True)
