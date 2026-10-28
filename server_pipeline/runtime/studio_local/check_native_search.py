import os,sys,json
from pathlib import Path
import numpy as np
from types import SimpleNamespace
base=Path(__file__).resolve().parent;sys.path.insert(0,str(base));os.environ['GODSEYE_DEVICE']='cpu';aff=os.sched_getaffinity(0)
import backend
os.sched_setaffinity(0,aff)
import exact_search
from core.temporal.beam_core import noise_tolerant_search as ns
exact_search.install(ns);reference=ns._expand
import native_expand
native_expand.install();exact_search.install(ns);optimized=ns._expand
rng=np.random.default_rng(42);cases=0
for threads in [1,8,16]:
 os.environ['GODSEYE_SEARCH_THREADS']=str(threads)
 for alternatives in [1,4,24]:
  for regime in range(4):
   states=np.array([rng.permutation(54) for _ in range(65)],np.uint8);states=np.concatenate([states,states,states[:15]])
   table=SimpleNamespace(states=states,quarter_turns=rng.integers(0,9,len(states)))
   beam=[SimpleNamespace(colors=rng.integers(0,6,54,dtype=np.uint8),score=float(rng.choice([.1,.2,.3,.1+.2]))+(1000000 if regime==3 else 0),path=('R',)*int(rng.integers(0,20))) for _ in range(21)]
   beam[3].colors=beam[0].colors.copy()
   targets=rng.integers(0,6,(alternatives,54),dtype=np.uint8);targets[rng.random(targets.shape)<.7]=7
   if regime==2:targets[:]=7
   ns._current_targets=list(targets)
   cfg=ns.NoiseSearchConfig(beam_width=17,chunk_rows=64,action_cost=0 if regime==0 else .1)
   rows=np.arange(len(states))
   a,e=reference(beam,table,rows,targets[0],cfg);b,f=optimized(beam,table,rows,targets[0],cfg)
   assert e==f and len(a)==len(b)
   for x,y in zip(a,b):assert x[0]==y[0] and np.array_equal(x[1],y[1]) and x[2:]==y[2:],(threads,alternatives,regime,x,y)
   cases+=1
(base/'runtime/search_optimization').mkdir(parents=True,exist_ok=True)
report={'cases':cases,'all_ranks_states_predecessors_mismatches_identical':True};(base/'runtime/search_optimization/native_parity.json').write_text(json.dumps(report));print(report)
