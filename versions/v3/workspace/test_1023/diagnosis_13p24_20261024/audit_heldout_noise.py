from pathlib import Path
source=(Path(__file__).resolve().parent/'refine_rigid_calibration.py').read_text().split('def fit(indices,focal):')[0]
start_at=source.index('selected=[]');end_at=source.index('views=[]')
source=source[:start_at]+'selected=eligible\n'+source[end_at:]
exec(compile(source,'heldout_rigid_setup','exec'))
camera=json.loads((D/'rigid_calibration_profile.json').read_text());training=set(camera['frames']);k=np.array(camera['K']);records=[]
for v in views:
 if v['frame'] in training:continue
 q=v['q'].copy();q[5]*=k[0,0]/K[0,0];xyz=BASE[v['slots']].astype(np.float64);xy=v['xy'].astype(np.float64)
 ok,rv,tv=cv2.solvePnP(xyz,xy,k,None,q[:3].copy(),q[3:6].copy(),True,flags=cv2.SOLVEPNP_ITERATIVE);assert ok
 def residual(p):return (q_project(np.r_[p,0.,0.],k)[v['slots']]-xy).ravel()
 fit=least_squares(residual,np.r_[rv.ravel(),tv.ravel()],loss='soft_l1',f_scale=1.,x_scale='jac',max_nfev=50);e=residual(fit.x);records.append(dict(frame=v['frame'],squared_error=float(e@e),residual_dof=len(e)-6,points=len(xy)))
sigma=float(np.sqrt(sum(r['squared_error'] for r in records)/sum(r['residual_dof'] for r in records)));report=dict(heldout_views=len(records),excluded_focal_fit_views=len(training),sigma_native=sigma,method='Pooled residual variance after fitting six extrinsics, excluding all views used to estimate focal',rows=records)
(D/'heldout_noise_audit.json').write_text(json.dumps(report,indent=2));print('heldout views',len(records),'sigma',sigma)
