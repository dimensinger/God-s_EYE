import os,sys,json,time
from pathlib import Path
os.sched_setaffinity(0,sorted(os.sched_getaffinity(0))[:8])
for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMBA_NUM_THREADS']:os.environ[k]='8'
D=Path(__file__).resolve().parent;T=D.parent;B=T/'v3_20261024_13p24';R=T/'v3r2_20261024_13p24';S=T/'validation_20261023/source';sys.path[:0]=[str(R),str(S/'extensions/latest/tools'),str(S/'extensions/latest/angle')]
from install_unwrapped import install
install(json.loads((B/'run_config.json').read_text())['prior_runtime'])
from new_runtime import make_query
from model import q_project,BASE
from refine_visible_trial import assignments_batch
import numpy as np
import cv2
from geometry_bridge import Q,bridge_matrix
from scipy.optimize import least_squares
from scipy.sparse import lil_matrix
start=time.perf_counter();cam=json.loads((B/'camera_estimate.json').read_text());K=np.array(cam['K']);rows=list(map(json.loads,(D/'pose_refit_dof/poses.jsonl').read_text().splitlines()));eligible=[r for r in rows if r['selected_valid'] and r['prediction']['candidates'][0]['model_selection']['parameters']==6 and len(r['record']['points'])>=6]
# Stratify over time to prevent the initial held inspection from dominating.
selected=[]
for block in np.array_split(np.arange(len(rows)),80):
 candidates=[r for r in eligible if int(block[0])<=r['frame_id']<=int(block[-1])]
 if candidates:selected.append(min(candidates,key=lambda r:r['prediction']['candidates'][0]['model_selection']['cost']))
views=[]
for r in selected:
 record=r['record'];box=record['roi_xyxy'];query=make_query(dict(frame_id=r['frame_id'],image_size=record['image_size'],rois=[dict(low=box[:2],high=box[2:],points=record['points'])]),K.tolist());q=np.array(r['prediction']['candidates'][0]['q']);xy=np.array([p.get('xy',p.get('xy_roi')) for p in query['points']]);types=np.array([p['type']=='center' for p in query['points']],int);H=np.array(query['H_full_to_roi']);a=assignments_batch([q],[xy],[types],H@np.array(query['K']))[0];slots=np.array(a['slots']);xyz=BASE[slots]
 if np.linalg.matrix_rank(xyz-xyz.mean(0))<3:continue
 native=q.copy();native[:3]=cv2.Rodrigues(Q.T@cv2.Rodrigues(q[:3])[0])[0].ravel();native[3:6]=Q.T@q[3:6];full=np.array([p['xy_full'] for p in record['points']]);projection=q_project(native,K);homogeneous=np.column_stack((projection,np.ones(len(projection))))@(H@bridge_matrix(K,record['image_size'])).T;assert np.allclose(homogeneous[:,:2]/homogeneous[:,2:],q_project(q,H@np.array(query['K'])),atol=1e-7);views.append(dict(frame=r['frame_id'],q=native,xy=full,slots=slots))
assert len(views)>=12
def fit(indices,focal):
 offsets=np.cumsum([0]+[2*len(views[i]['xy']) for i in indices]);sparsity=lil_matrix((offsets[-1],1+6*len(indices)),dtype=int)
 for j,i in enumerate(indices):sparsity[offsets[j]:offsets[j+1],0]=1;sparsity[offsets[j]:offsets[j+1],1+6*j:7+6*j]=1
 def residual(x,weighted=True):
  k=K.copy();k[0,0]=k[1,1]=x[0];parts=[]
  for j,i in enumerate(indices):
   v=views[i];q=np.r_[x[1+6*j:7+6*j],0.,0.];e=(q_project(q,k)[v['slots']]-v['xy']).ravel();parts.append(e/(np.sqrt(len(v['xy'])) if weighted else 1.))
  return np.concatenate(parts)
 x=np.r_[focal,np.concatenate([views[i]['q'][:6] for i in indices])];lo=np.full_like(x,-np.inf);hi=np.full_like(x,np.inf);lo[0]=300.;hi[0]=6000.
 result=least_squares(residual,x,jac_sparsity=sparsity.tocsr(),bounds=(lo,hi),loss='soft_l1',f_scale=1.,x_scale='jac',max_nfev=200,ftol=1e-9,xtol=1e-9,gtol=1e-9)
 return dict(focal=float(result.x[0]),rms=float(np.sqrt(np.mean(residual(result.x,False)**2))),success=bool(result.success),nfev=result.nfev,cost=float(result.cost))
indices=np.arange(len(views));fits=[]
for seed in [800.,1600.,2800.]:
 f=fit(indices,seed);fits.append(f);print('multistart',seed,f,flush=True)
full=min(fits,key=lambda f:f['cost']);jack=[]
for block in np.array_split(indices,5):
 f=fit(np.setdiff1d(indices,block),full['focal']);jack.append(f);print('block',f,flush=True)
report=dict(geometry_only=True,source='Automatically selected rigid models with >=6 points, nonplanar matched geometry, temporal stratification',views=[v['frame'] for v in views],point_counts=[len(v['xy']) for v in views],old_focal=float(K[0,0]),fits=fits,block_deletions=jack,median_block_focal=float(np.median([f['focal'] for f in jack])),seconds=time.perf_counter()-start)
(D/'rigid_calibration_audit.json').write_text(json.dumps(report,indent=2));print('DONE',json.dumps(report))
