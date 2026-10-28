"""Per-video, geometry-only focal fit. No previous video's focal or solve score."""
import numpy as np,cv2
from scipy.optimize import least_squares,linear_sum_assignment
from scipy.sparse import lil_matrix
from core.shared.cube_model import CENTERS_3D,get_dynamic_corners

def estimate(records,size,pose_call,progress):
 w,h=size;scale=max(size);seed=np.array([[scale*.8333333,0,w/2],[0,scale*.8333333,h/2],[0,0,1.]])
 eligible=[r for r in records if len(r['points'])>=6]
 indices=np.unique(np.linspace(0,max(0,len(eligible)-1),min(32,len(eligible))).astype(int));data=[];initial=[];ids=[];excluded=[]
 for j,i in enumerate(indices):
  r=eligible[i];progress('独立内参：几何视角 %d/%d'%(j+1,len(indices)))
  try:
   result=pose_call(r,seed);c=result['result']['prediction']['candidates'][0]
   if max(abs(c[k]-round(c[k]/90)*90) for k in ['theta1_deg','theta2_deg'])>8:continue
   rv=np.asarray(c['rvec']).reshape(3);tv=np.asarray(c['tvec']).reshape(3);xyz=[];xy=[]
   for kind,pts in [('vertex',get_dynamic_corners(c['axis'],round(c['theta1_deg']/90)*90,round(c['theta2_deg']/90)*90)),('center',CENTERS_3D)]:
    seen=np.array([p['xy_full'] for p in r['points'] if p['kind']==kind])
    if not len(seen):continue
    proj=cv2.projectPoints(pts,rv,tv,seed,None)[0].reshape(-1,2);a,b=linear_sum_assignment(np.linalg.norm(seen[:,None]-proj[None],axis=2));xyz.extend(pts[b]);xy.extend(seen[a])
   if len(xyz)<6 or np.linalg.matrix_rank(np.asarray(xyz)-np.mean(xyz,axis=0))<3:continue
   data.append((np.asarray(xyz),np.asarray(xy)));initial.append(np.r_[rv,tv]);ids.append(r['frame_key'])
  except Exception as e:excluded.append(dict(frame=r['frame_key'],error=str(e)))
 if len(data)<6:raise ValueError('独立内参估计的有效刚体视角不足6个（实际%d）；已保留选中帧，请补充视频视角。'%len(data))
 initial=np.asarray(initial);mean_count=np.mean([len(x) for x,y in data])
 def fit(ix,focal,poses):
  def residual(v):
   k=seed.copy();k[0,0]=k[1,1]=v[0];errors=[]
   for j,i in enumerate(ix):
    xyz,xy=data[i];p=v[1+6*j:7+6*j];errors.extend(((cv2.projectPoints(xyz,p[:3],p[3:],k,None)[0].reshape(-1,2)-xy)*np.sqrt(mean_count/len(xyz))).ravel())
   return errors
  n=sum(2*len(data[i][0]) for i in ix);sp=lil_matrix((n,1+6*len(ix)));offset=0
  for j,i in enumerate(ix):
   count=2*len(data[i][0]);sp[offset:offset+count,0]=1;sp[offset:offset+count,1+6*j:7+6*j]=1;offset+=count
  x=np.r_[focal,poses[ix].ravel()];lo=np.full_like(x,-np.inf);hi=np.full_like(x,np.inf);lo[0]=scale*.15625;hi[0]=scale*3.125
  return least_squares(residual,x,bounds=(lo,hi),loss='soft_l1',f_scale=2,x_scale='jac',jac_sparsity=sp.tocsr(),max_nfev=200)
 ix=np.arange(len(data));progress('独立内参：多起点拟合与分段稳定性检查')
 fits=[fit(ix,scale*s,initial) for s in [.4166667,.8333333,1.4583333]];best=min(fits,key=lambda f:f.cost);poses=best.x[1:].reshape(-1,6)
 jack=[float(fit(np.setdiff1d(ix,group),best.x[0],poses).x[0]) for group in np.array_split(ix,min(5,len(ix)))];focal=float(np.median(jack));k=seed.copy();k[0,0]=k[1,1]=focal
 if focal<scale*.162 or focal>scale*3.12:raise ValueError('内参估计接近搜索边界，无法可靠标定；未套用旧焦距。')
 sensitivity=float(np.ptp(np.percentile(jack,[10,90]))/focal)
 return dict(K=k.tolist(),frames=ids,excluded=excluded,estimated=['fx=fy'],assumed=dict(principal_point=[w/2,h/2],distortion=[0]*5,square_pixels=True),seed_is_only_initialization=True,multistart_focals=[float(f.x[0]) for f in fits],block_delete_focals=jack,relative_sensitivity=sensitivity,stability_warning=sensitivity>.05,selection='median temporal block deletion; geometry only')
