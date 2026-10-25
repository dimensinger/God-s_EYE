import os,sys,json
from pathlib import Path
os.sched_setaffinity(0,sorted(os.sched_getaffinity(0))[:8])
for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:os.environ[k]='1'
D=Path(__file__).resolve().parent;T=D.parent;sys.path[:0]=[str(T/'v3r2_20261024_13p24'),str(T/'validation_20261023/source')]
import numpy as np
from core.temporal.beam_core import noise_tolerant_search as ns
from experiment_1024_support_log import install_loss
from exact_search import install
from fast_small_expand import install as install_fast
install_loss(ns);reference=ns._expand;install(ns);install_fast(ns)
from complete_actions import load
tables=load(physical=True);table=tables.c3;rng=np.random.default_rng(42);solved=ns.scramble_to_s0('');target=solved.copy();target[rng.choice(54,25,replace=False)]=7;ns._current_targets=[target];report=[]
for depth in [1,2,3]:
 for weight in [.5,1.]:
  beam=[ns._Candidate(solved[table.states[int(rng.choice(table.rows(2)))]].copy(),tuple(['R']*(i%3)),float(i%5)*.123456789) for i in range(24)]
  cfg=ns.NoiseSearchConfig(beam_width=64,outlier_cost=.25*weight,mismatch_cost=weight);rows=table.rows(depth)
  a,ae=reference(beam,table,rows,target,cfg);b,be=ns._expand(beam,table,rows,target,cfg)
  assert ae==be and len(a)==len(b)
  for x,y in zip(a,b):assert x[0]==y[0] and np.array_equal(x[1],y[1]) and x[2:]==y[2:],(depth,weight,x[0],y[0])
  report.append(dict(depth=depth,weight=weight,evaluated=ae,equal=True))
(D/'physical_flick_search_exactness.json').write_text(json.dumps(report,indent=2));print('PASS',len(report),'cases against original NumPy expansion')
