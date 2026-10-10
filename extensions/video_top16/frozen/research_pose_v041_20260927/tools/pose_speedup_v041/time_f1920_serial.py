"""Serial warm timing of two locked solvers on20 predeclared observations."""
import time
import numpy as np
from .common import CONFIG,read,write
from .full500 import DATA,LIB,BASE,OUT,init
from .run_distance_ab100 import jsonl
from .coverage import select_B
from .refine import solve_starts

def main():
    from . import full500
    from tools.pose_speedup_v03.l0_solver import predict
    assert all(read(OUT/'summary.json')[m]['n']==500 for m in ('B','C1'))
    observations=jsonl(DATA/'observations.jsonl');ids=read(OUT/'manifest.json')['timing_indices']
    init('C1');cfg=read(CONFIG)
    def call(mode,o):
        if mode=='C1':return predict(o,full500.INDEX)
        starts,_=select_B(o,LIB);return solve_starts(o,starts,cfg)
    report=dict(indices=ids,frames=20,workers=1,threads=1,warmup_frames=2,
        excludes='offline GT judging and model loading; includes full B retrieval and refinement',results={})
    for mode in ('C1','B'):
        for i in (0,2):call(mode,observations[i])
        rows=[]
        for i in ids:
            started=time.perf_counter();result=call(mode,observations[i]);elapsed=(time.perf_counter()-started)*1000
            stored=read(OUT/mode/f'{i:04d}.json')['prediction']
            assert len(result['candidates'])==len(stored['candidates'])
            for a,b in zip(result['candidates'],stored['candidates']):
                assert np.allclose(a['rvec']+a['tvec']+[a['theta1_deg'],a['theta2_deg']],b['rvec']+b['tvec']+[b['theta1_deg'],b['theta2_deg']],rtol=0,atol=1e-7)
            rows.append(dict(frame=i,ms=elapsed,candidates=len(result['candidates'])))
        values=[r['ms'] for r in rows]
        report['results'][mode]=dict(p50_ms=float(np.percentile(values,50)),p95_ms=float(np.percentile(values,95)),rows=rows)
        write(OUT/'serial_timing20.json',report);print(mode,report['results'][mode]['p95_ms'],flush=True)
    print('SERIAL_TIMING_COMPLETE',flush=True)
if __name__=='__main__':main()
