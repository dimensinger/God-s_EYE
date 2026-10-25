import os,sys,json,time,math
from pathlib import Path
os.sched_setaffinity(0,sorted(os.sched_getaffinity(0))[:8])
for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMBA_NUM_THREADS']:os.environ[k]='8'
D=Path(__file__).resolve().parent;T=D.parent;B=T/'v3_20261024_13p24';R=T/'v3r2_20261024_13p24';S=T/'validation_20261023/source';cfg=json.loads((B/'run_config.json').read_text());sys.path[:0]=[str(R),str(S/'extensions/latest/tools'),str(S/'extensions/latest/angle')]
from install_unwrapped import install
install(cfg['prior_runtime'])
from new_runtime import make_query
from pose_model_selection import select
cam=json.loads((B/'camera_estimate.json').read_text());K=cam['K'];n=2*sum(cam['point_counts']);sigma_native=cam['rms_pixels']*math.sqrt(n/(n-6*len(cam['point_counts'])-1));start=time.perf_counter();counts={};O=D/'pose_refit_dof';O.mkdir(exist_ok=True)
done={json.loads(x)['frame_id'] for x in (O/'poses.jsonl').read_text().splitlines()} if (O/'poses.jsonl').exists() else set()
for x in (O/'audit.jsonl').read_text().splitlines() if (O/'audit.jsonl').exists() else []:
 a=json.loads(x);key=str(a.get('selected',{}).get('parameters','fallback'));counts[key]=counts.get(key,0)+1
with (O/'poses.jsonl').open('a') as out,(O/'audit.jsonl').open('a') as audits:
 for line in (B/'full_run/pose_results.jsonl').open():
  p=json.loads(line)
  if p['frame_id'] in done:continue
  r=p['record'];box=r.get('roi_xyxy');audit=dict(changed=False,reason='no_pose');prediction=None
  if box and p.get('prediction'):
   live=dict(frame_id=p['frame_id'],image_size=r['image_size'],rois=[dict(low=box[:2],high=box[2:],points=r['points'])]);q=make_query(live,K)
   prediction,audit=select(q,p['prediction']['raw_engine_prediction_selected'],sigma_roi=sigma_native*320/(box[2]-box[0]))
   prediction['candidates']=prediction['candidates'][:1]
  key=str(audit.get('selected',{}).get('parameters','fallback'));counts[key]=counts.get(key,0)+1
  out.write(json.dumps(dict(frame_id=p['frame_id'],prediction=prediction,selected_valid=audit['changed'],record=r,original_reliability=p['pose_reliability']))+'\n');out.flush();audit['frame']=p['frame_id'];audits.write(json.dumps(audit)+'\n');audits.flush()
  if p['frame_id']%100==0:print(p['frame_id'],counts,flush=True)
(O/'summary.json').write_text(json.dumps(dict(seconds=time.perf_counter()-start,sigma_native=sigma_native,model_counts=counts,input='Original keypoints and top16 seeds; same independently estimated K; all points and native strict/physical checks'),indent=2));print('DONE',counts,flush=True)
