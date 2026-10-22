"""固定视觉缓存对照：CNN、掩膜CNN和HSV统计，不使用目标终态评分。"""
import sys,json,time
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from experiments.red_orange_ambiguity.run import orientations,mod,base
from core.module_d_state.cnn_synthesizer import assign_cnn
from core.temporal.beam_core.observation_alignment import align_body_colors
from core.temporal.beam_core.solver import scramble_to_s0
from core.temporal.engine.cube_state import CubeStateEngine

def hsv_id(h,s,v):
 if v<20:return 7
 if s<55:return 0
 if h<4 or h>170:return 4
 if h<20:return 5
 if h<40:return 1
 if h<85:return 2
 if h<140:return 3
 return 7

def main():
 p=ROOT/'output/img2251_test_20261022';cache=p/'color_recovery_cache_v2';rows=json.loads((cache/'observations.json').read_text());parity=json.loads((cache/'parity.json').read_text());assert all(x['equal'] for x in parity),'Resolve baseline parity first'
 all_frames='--all' in sys.argv
 out=p/('color_recovery_search_all' if all_frames else 'color_recovery_search');out.mkdir(exist_ok=False);original=json.loads((p/'run_1/search_result.json').read_text());runtime=json.loads((p/'run_1/private_runtime_paths.json').read_text());tables=base.load_transition_tables(Path(runtime['table_dir']));initial=scramble_to_s0(json.loads((p/'input.json').read_text())['scramble']);sol=np.array(CubeStateEngine.solved().get_all_facelets());reports={}
 for method,ambiguity in ([('hsv',True),('hsv',False),('blue_guard',True)] if all_frames else [('masked_cnn',True),('hsv',True),('hsv',False),('blue_guard',True)]):
  targets={};colors_out={}
  for d in rows:
   if not all_frames and not d['originally_accepted']:continue
   probs=np.array(d['masked_probabilities'] if method=='masked_cnn' else d['probabilities']);valid=np.zeros(54,bool);valid[d['indices']]=d['strict']
   if method in ('hsv','blue_guard'):
    for stat in d['statistics']:
     i=stat['raw_index'];h,s,v=stat['hsv_median'];cid=hsv_id(h,s,v)
     if method=='hsv' or (cid==3 and s>=80):
      probs[i]=0;probs[i,cid if cid<6 else 6]=1
   colors,_,_=assign_cnn(probs,valid);raw=np.array(colors)[d['source_index_for_normalized_grid']];colors_out[d['frame']]=raw.tolist()
   if ambiguity:opts=orientations(raw)
   else:
    target,vis,_=align_body_colors(raw);opts=[target] if vis else []
   if opts:targets[d['frame']]=opts
  name=method+('_ro' if ambiguity else '_hard');print(name,len(targets),flush=True);start=time.perf_counter()
  if ambiguity:mod.TARGETS=targets;search=mod.search_observations
  else:search=base.search_observations
  r=search(initial,0,[base.Observation(f,ts[0]) for f,ts in targets.items()],tables=tables,config=base.NoiseSearchConfig(**original['config']));c=r['candidates'][0];replay=base.replay_moves(initial,c['path']);assert np.array_equal(replay,c['colors']);reports[name]=dict(observations=len(targets),moves=len(c['path']),solved_facelets=int(sum(replay==sol)),early_moves=sum(len(t['moves']) for t in c['trace'] if t['frame']<190),seconds=time.perf_counter()-start)
  (out/f'{name}.json').write_text(json.dumps(r,default=lambda x:x.tolist()));(out/f'{name}_colors.json').write_text(json.dumps(colors_out));(out/'summary.json').write_text(json.dumps(reports,indent=2));print(reports[name],flush=True)
if __name__=='__main__':main()
