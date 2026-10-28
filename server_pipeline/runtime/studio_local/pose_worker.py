import os,sys,json,time,contextlib,traceback,subprocess
from pathlib import Path
P=Path(__file__).resolve().parent;G=P.parent;T=G/'test_1023';S=T/'validation_20261023/source';TOOLS=S/'extensions/latest/tools';R=T/'v3r2_20261024_13p24'
os.sched_setaffinity(0,sorted(os.sched_getaffinity(0))[:max(1,int(os.environ.get('GODSEYE_CPU_LIMIT','16')))])
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMBA_NUM_THREADS'):os.environ[k]=os.environ.get('GODSEYE_THREADS','8')
from deployment import load_config,relocate,DEVICE
cfg=load_config();out=P/'runtime/pose'/str(os.getpid());out.mkdir(parents=True,exist_ok=True)
sys.path[:0]=[str(R),str(TOOLS),str(S),str(S/'extensions/latest/angle')]
os.environ.update(YYF_LAYER_MODE='unwrapped',GODSEYE_TOP16_ASSETS=cfg['top16_assets'],GODSEYE_CUBE_POLISH_LIBRARY=cfg['cube_polish'],YYF_OFFLINE_ENFORCE='1',YYF_OFFLINE_LOG=str(out/'offline.jsonl'))
engine=adapter=diag=None
def initialize():
 global engine,adapter,diag
 if engine is not None:return
 from new_runtime import initialize as init
 engine,adapter,receipt=init(cfg['source_root'],cfg['prior_runtime'],cfg['packed'],cfg['angular'],cfg['shared'],out,cfg['native_scanline'],cfg['dependency_patch'])
 (out/'initialization.json').write_text(json.dumps(receipt,default=lambda x:x.tolist()))
 diag=subprocess.Popen([sys.executable,'-u','-S',str(S/'extensions/latest/offline/bootstrap.py'),str(TOOLS/'diagnostics_worker.py')],stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=sys.stderr,text=True,bufsize=1)
 from threadpoolctl import threadpool_limits
 threadpool_limits(int(os.environ.get('GODSEYE_THREADS','8')))
def run(req):
 started=time.perf_counter();initialize()
 from new_runtime import make_query
 from pose_model_selection import select
 from reassess_effective_observations import native_observation
 r=req['record'];K=req['K']
 if len(r['points'])<4:raise ValueError('至少需要4个有效观测点；未生成姿态。请补点或暂存跳过。')
 live=dict(frame_id=int(r['frame_key']),image_size=r['image_size'],rois=[dict(low=r['roi_xyxy'][:2],high=r['roi_xyxy'][2:],points=r['points'])])
 query=make_query(live,K);adapter.reset();tick=time.perf_counter();prediction=engine.infer(query);infer=time.perf_counter()-tick
 if not prediction['candidates']:raise ValueError('当前点集未找到姿态候选，请检查关键点或框。')
 prediction,audit=select(query,prediction,sigma_roi=req['sigma_native']*320/(r['roi_xyxy'][2]-r['roi_xyxy'][0]))
 # Preserve all returned candidates instead of truncating to top-1.
 prediction['candidates']=prediction['candidates'][:16]
 diag.stdin.write(json.dumps(dict(command='evaluate',observation=native_observation(r,K),prediction=prediction))+'\n');diag.stdin.flush()
 response=json.loads(diag.stdout.readline())
 if not response['ok']:raise RuntimeError(response['error'])
 return dict(result=response['result'],model_selection=audit,raw_prediction=prediction,inference_seconds=infer,total_seconds=time.perf_counter()-started)
for line in sys.stdin:
 try:
  req=json.loads(line)
  if req.get('command')=='close':break
  with contextlib.redirect_stdout(sys.stderr):
   if req.get('command')=='initialize':initialize();result=dict(ready=True)
   else:result=run(req)
  print(json.dumps(dict(ok=True,result=result),default=lambda x:x.tolist()),flush=True)
 except Exception:print(json.dumps(dict(ok=False,error=traceback.format_exc())),flush=True)
if diag:
 diag.stdin.write('{"command":"close"}\n');diag.stdin.flush();diag.wait(timeout=30)
