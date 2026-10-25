import os,sys,json,subprocess,time
from pathlib import Path
os.sched_setaffinity(0,sorted(os.sched_getaffinity(0))[:8])
for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:os.environ[k]='1'
D=Path(__file__).resolve().parent;T=D.parent;R=T/'v3r2_20261024_13p24';sys.path[:0]=[str(R),str(T/'validation_20261023/source')]
import numpy as np
from complete_actions import permutations,PHYSICAL_FLICK_ACTIONS as ACTIONS
start=time.perf_counter();O=R/'physical_flick_tables';O.mkdir(exist_ok=False);actions=permutations(ACTIONS);actions.tofile(O/'actions.bin')
assert len({p.tobytes() for p in actions})==27
assert all(any(np.array_equal(q,np.argsort(p)) for q in actions) for p in actions)
subprocess.run(['g++','-O3','-std=c++17',str(R/'build_complete_table.cpp'),'-o',str(O/'build')],check=True)
subprocess.run([str(O/'build'),str(O),'5'],check=True)
states=np.fromfile(O/'states.bin',np.uint8).reshape(-1,54);parents=np.fromfile(O/'parents.bin',np.int32).reshape(-1,2);depths=np.fromfile(O/'depths.bin',np.uint8)
assert len(states)==len(parents)==len(depths)
for lo in range(1,len(states),10000):
 hi=min(lo+10000,len(states));pa=parents[lo:hi];assert np.all(pa[:,0]<np.arange(lo,hi));assert np.array_equal(states[lo:hi],np.take_along_axis(states[pa[:,0]],actions[pa[:,1]],axis=1));assert np.array_equal(depths[lo:hi],depths[pa[:,0]]+1)
for name,a in [('states',states),('parents',parents),('depths',depths)]:np.save(O/(name+'.npy'),a)
report=dict(actions=ACTIONS,inverse_closed=True,all_parent_permutations_verified=True,counts={str(i):int(np.sum(depths==i)) for i in range(6)},seconds=time.perf_counter()-start,old_tables_unchanged=True)
(O/'verification.json').write_text(json.dumps(report,indent=2));print(json.dumps(report))
