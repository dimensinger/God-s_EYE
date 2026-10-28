import os,sys,time,json,subprocess
from pathlib import Path
START=time.perf_counter();W=Path(__file__).resolve().parent
os.sched_setaffinity(0,sorted(os.sched_getaffinity(0))[:8])
for k in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS']:os.environ[k]='8'
stages={}
for name in ['prepare_cache','calibrate_detect','fit_camera','launch_full']:
 t=time.perf_counter()
 with (W/(name+'.log')).open('w') as log:p=subprocess.run([sys.executable,'-u',str(W/(name+'.py'))],stdout=log,stderr=subprocess.STDOUT)
 stages[name]=dict(seconds=time.perf_counter()-t,exit_code=p.returncode);print(name,stages[name],flush=True)
 (W/'workflow_timing.json').write_text(json.dumps(dict(version='GE-20261024-STABLE-8L-v3r2-experimental',stages=stages,wall_seconds=time.perf_counter()-START,complete=p.returncode==0 and name=='launch_full'),indent=2))
 if p.returncode:print((W/(name+'.log')).read_text()[-5000:],flush=True);sys.exit(p.returncode)
