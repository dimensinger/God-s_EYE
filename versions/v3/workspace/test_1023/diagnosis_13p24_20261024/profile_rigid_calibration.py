from pathlib import Path
source=(Path(__file__).resolve().parent/'refine_rigid_calibration.py').read_text()
exec(compile(source.split('def fit(indices,focal):')[0],'rigid_calibration_setup','exec'))
from scipy.optimize import minimize_scalar
def evaluate(focal,indices,details=False):
 k=K.copy();k[0,0]=k[1,1]=focal;score=0.;errors=[];poses=[]
 for i in indices:
  v=views[i];q=v['q'].copy();q[5]*=focal/K[0,0];xyz=BASE[v['slots']].astype(np.float64);xy=v['xy'].astype(np.float64)
  ok,rv,tv=cv2.solvePnP(xyz,xy,k,None,q[:3].copy(),q[3:6].copy(),True,flags=cv2.SOLVEPNP_ITERATIVE);assert ok
  def residual(p):return (q_project(np.r_[p,0.,0.],k)[v['slots']]-xy).ravel()/np.sqrt(len(xy))
  fit=least_squares(residual,np.r_[rv.ravel(),tv.ravel()],loss='soft_l1',f_scale=1.,x_scale='jac',max_nfev=50,ftol=1e-9,xtol=1e-9,gtol=1e-9)
  score+=fit.cost;errors.extend(residual(fit.x)*np.sqrt(len(xy)));poses.append(fit.x.tolist())
 return dict(cost=score,rms=float(np.sqrt(np.mean(np.square(errors)))),poses=poses) if details else score
def profile(indices):
 fit=minimize_scalar(lambda f:evaluate(f,indices),bounds=(300.,6000.),method='bounded',options={'xatol':.01,'maxiter':60});detail=evaluate(fit.x,indices,True);return dict(focal=float(fit.x),cost=float(fit.fun),success=bool(fit.success),nfev=fit.nfev,rms=detail['rms'])
indices=np.arange(len(views));full=profile(indices);print('PROFILE',full,flush=True);jack=[]
for block in np.array_split(indices,5):
 f=profile(np.setdiff1d(indices,block));jack.append(f);print('BLOCK',f,flush=True)
assert full['success'] and all(f['success'] for f in jack)
selected=float(np.median([f['focal'] for f in jack]));detail=evaluate(selected,indices,True);k=K.copy();k[0,0]=k[1,1]=selected
report=dict(geometry_only=True,selection='Median temporal block-deletion focal; per-focal six-parameter pose optimization on 53 automatic rigid views',K=k.tolist(),frames=[v['frame'] for v in views],point_counts=[len(v['xy']) for v in views],old_focal=float(K[0,0]),full=full,block_deletions=jack,rms_pixels=detail['rms'],profile=[dict(focal=selected*s,cost=evaluate(selected*s,indices)) for s in [.8,.9,1.,1.1,1.2]],seconds=time.perf_counter()-start)
(D/'rigid_calibration_profile.json').write_text(json.dumps(report,indent=2));print('DONE',json.dumps(report))
