import os
os.sched_setaffinity(0,sorted(os.sched_getaffinity(0))[:8])
for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:os.environ[k]='8'
from pathlib import Path
import sys,json,time
W=Path(__file__).resolve().parent;sys.path.insert(0,str(W.parent/'validation_20261023/source'))
import numpy as np,cv2
from scipy.optimize import least_squares,linear_sum_assignment
from core.shared.cube_model import CENTERS_3D,get_dynamic_corners
start=time.perf_counter();info=json.loads((W/'video_info.json').read_text());K=np.array(info['K_seed'],float);scale=max(info['width'],info['height']);data=[];initial=[];ids=[];excluded=[]
for r in json.loads((W/'calibration/poses.json').read_text()):
 cs=r['prediction']['prediction']['candidates']
 if not cs:excluded.append([r['frame_id'],'no_pose']);continue
 c=cs[0]
 if max(abs(c[k]-round(c[k]/90)*90) for k in ['theta1_deg','theta2_deg'])>8:excluded.append([r['frame_id'],'turn_in_progress']);continue
 rv=np.array(c['rvec']).reshape(3);tv=np.array(c['tvec']).reshape(3);xyz=[];xy=[]
 for kind,pts in [('vertex',get_dynamic_corners(c['axis'],round(c['theta1_deg']/90)*90,round(c['theta2_deg']/90)*90)),('center',CENTERS_3D)]:
  seen=np.array([p['xy_full'] for p in r['record']['points'] if p['kind']==kind])
  if not len(seen):continue
  proj=cv2.projectPoints(pts,rv,tv,K,None)[0].reshape(-1,2);a,b=linear_sum_assignment(np.linalg.norm(seen[:,None]-proj[None],axis=2));xyz.extend(pts[b]);xy.extend(seen[a])
 if len(xyz)<6 or np.linalg.matrix_rank(np.asarray(xyz)-np.mean(xyz,axis=0))<3:excluded.append([r['frame_id'],'insufficient_3d_constraints']);continue
 data.append((np.asarray(xyz),np.asarray(xy)));initial.append(np.r_[rv,tv]);ids.append(r['frame_id'])
if len(data)<6:raise RuntimeError('Insufficient independent geometric views for v3 calibration: '+str(ids))
initial=np.asarray(initial);mean_count=np.mean([len(x) for x,y in data])
def residual(v,indices,weighted=True):
 k=K.copy();k[0,0]=k[1,1]=v[0];out=[]
 for j,i in enumerate(indices):
  xyz,xy=data[i];q=v[1+6*j:7+6*j];e=cv2.projectPoints(xyz,q[:3],q[3:],k,None)[0].reshape(-1,2)-xy
  out.extend((e*(np.sqrt(mean_count/len(xyz)) if weighted else 1)).ravel())
 return np.asarray(out)
def fit(indices,focal,poses):
 x=np.r_[focal,poses[indices].ravel()];lo=np.full_like(x,-np.inf);hi=np.full_like(x,np.inf);lo[0]=scale*.15625;hi[0]=scale*3.125
 return least_squares(residual,x,args=(indices,),bounds=(lo,hi),loss='soft_l1',f_scale=2,x_scale='jac',max_nfev=200)
allids=np.arange(len(data));fits=[fit(allids,scale*s,initial) for s in [.4166667,.8333333,1.4583333]];full=min(fits,key=lambda f:f.cost);poses=full.x[1:].reshape(-1,6)
# Block deletions test temporal sample sensitivity. Each block is omitted in turn;
# held-out poses are refitted using their image points only, without color/search.
groups=np.array_split(allids,min(5,len(data)));jack=[];held=[]
for group in groups:
 train=np.setdiff1d(allids,group);f=fit(train,full.x[0],poses);jack.append(float(f.x[0]));k=K.copy();k[0,0]=k[1,1]=f.x[0];errors=[]
 for i in group:
  xyz,xy=data[i]
  def reproj(q):return (cv2.projectPoints(xyz,q[:3],q[3:],k,None)[0].reshape(-1,2)-xy).ravel()
  q=least_squares(reproj,poses[i],loss='soft_l1',f_scale=2,max_nfev=100);errors.extend(reproj(q.x))
 held.append(dict(held_out_frames=[ids[i] for i in group],focal_px=float(f.x[0]),rms_pixels=float(np.sqrt(np.mean(np.square(errors))))))
selected=float(np.median(jack));K[0,0]=K[1,1]=selected
errs=[]
for i,(xyz,xy) in enumerate(data):
 def reproj(q):return (cv2.projectPoints(xyz,q[:3],q[3:],K,None)[0].reshape(-1,2)-xy).ravel()
 q=least_squares(reproj,poses[i],loss='soft_l1',f_scale=2,max_nfev=100);errs.extend(reproj(q.x))
lo,hi=np.percentile(jack,[10,90]);rel=float((hi-lo)/selected)
report=dict(version='GE-20261024-STABLE-8L-v3r2-experimental',K=K.tolist(),image_size=[info['width'],info['height']],estimated=['shared focal length fx=fy'],assumed=dict(principal_point=[info['width']/2,info['height']/2],distortion=[0]*5,square_pixels=True),frames=ids,point_counts=[len(x) for x,y in data],excluded_views=excluded,rms_pixels=float(np.sqrt(np.mean(np.square(errs)))),multistart_focals=[float(f.x[0]) for f in fits],full_fit_focal=float(full.x[0]),block_delete_focals=jack,block_validation=held,selection='Median of five temporal block-deletion geometric focal estimates; equal total view weight; no color or search outcome input',sensitivity_percentile10_90=[float(lo),float(hi)],relative_sensitivity=rel,stability_warning=rel>.05,interval_is_confidence_interval=False,fit_seconds=time.perf_counter()-start,geometric_only=True)
report['near_fit_bound']=selected<scale*.162 or selected>scale*3.12;report['multistart_spread_pixels']=float(np.ptp(report['multistart_focals']));report['calibration_seconds']=json.loads((W/'calibration/timing.json').read_text())['seconds']+report['fit_seconds']
(W/'camera_estimate.json').write_text(json.dumps(report,indent=2));print(json.dumps(report),flush=True)
