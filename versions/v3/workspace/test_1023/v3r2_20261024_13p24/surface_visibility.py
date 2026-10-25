"""Ray-depth visibility of three opaque rotating cube layers, in native pixels."""
import numpy as np,cv2
import inspect,textwrap,types
from core.shared.cube_model import HALF
def prepare(obs,K):
 R=cv2.Rodrigues(np.asarray(obs.rvec))[0];t=np.asarray(obs.tvec).reshape(3);axis={'x':0,'y':1,'z':2}[obs.axis or 'z'];layers=[];corners=[]
 for lo,hi,angle in [(-HALF,-.5,obs.theta2_deg),(-.5,.5,0.),(.5,HALF,-obs.theta1_deg)]:
  rv=np.zeros(3);rv[axis]=np.deg2rad(angle);turn=cv2.Rodrigues(rv)[0];low=np.full(3,-HALF);high=np.full(3,HALF);low[axis]=lo;high[axis]=hi
  xyz=np.array([[x,y,z] for x in [low[0],high[0]] for y in [low[1],high[1]] for z in [low[2],high[2]]]);camera=(xyz@turn.T)@R.T+t;uv=camera@K.T;corners.append(uv[:,:2]/uv[:,2:]);layers.append((turn,low,high))
 xy=np.concatenate(corners);h,w=obs.image_bgr.shape[:2];x0=max(0,int(np.floor(xy[:,0].min()))-2);x1=min(w,int(np.ceil(xy[:,0].max()))+3);y0=max(0,int(np.floor(xy[:,1].min()))-2);y1=min(h,int(np.ceil(xy[:,1].max()))+3)
 if x1<=x0 or y1<=y0:raise ValueError('Projected cube outside image')
 yy,xx=np.mgrid[y0:y1,x0:x1];rays=np.stack((xx,yy,np.ones_like(xx)),axis=-1)@np.linalg.inv(K).T;body_rays=rays@R;origin=-R.T@t;depth=np.full(xx.shape,np.inf)
 for turn,low,high in layers:
  o=origin@turn;d=body_rays@turn;parallel=np.abs(d)<1e-14;safe=np.where(parallel,1.,d);a=(low-o)/safe;b=(high-o)/safe;near=np.minimum(a,b);far=np.maximum(a,b);inside=(o>=low)&(o<=high);near=np.where(parallel,np.where(inside,-np.inf,np.inf),near);far=np.where(parallel,np.where(inside,np.inf,-np.inf),far);entry=near.max(axis=-1);exit=far.min(axis=-1);entry=np.where((exit>=np.maximum(entry,0))&(entry>0),entry,np.inf);depth=np.minimum(depth,entry)
 return dict(box=(x0,y0,x1,y1),rays=rays,depth=depth,R=R,t=t,scratch=np.zeros((h,w),np.uint8),removed_pixels=0,total_pixels=0)
def clipped_mask(obs,data,center,normal,polygon):
 h,w=obs.image_bgr.shape[:2];x,y,bw,bh=cv2.boundingRect(np.int32(polygon));x0=max(0,x);y0=max(0,y);x1=min(w,x+bw);y1=min(h,y+bh);scratch=data['scratch'];scratch[y0:y1,x0:x1]=0
 bx0,by0,bx1,by1=data['box'];lo_x=max(x0,bx0);lo_y=max(y0,by0);hi_x=min(x1,bx1);hi_y=min(y1,by1)
 if hi_x<=lo_x or hi_y<=lo_y:return scratch
 rays=data['rays'][lo_y-by0:hi_y-by0,lo_x-bx0:hi_x-bx0];nearest=data['depth'][lo_y-by0:hi_y-by0,lo_x-bx0:hi_x-bx0];n=data['R']@normal;point=data['R']@center+data['t'];denominator=rays@n
 with np.errstate(divide='ignore',invalid='ignore'):z=(n@point)/denominator
 visible=np.isfinite(z)&(z>0)&(z<=nearest+1e-7*np.maximum(1.,np.abs(z)))
 source=obs.cube_mask[lo_y:hi_y,lo_x:hi_x];scratch[lo_y:hi_y,lo_x:hi_x]=np.where(visible,source,0)
 pm=np.zeros((y1-y0,x1-x0),np.uint8);cv2.fillPoly(pm,[np.int32(polygon)-[x0,y0]],255);original=cv2.bitwise_and(pm,obs.cube_mask[y0:y1,x0:x1]);clipped=cv2.bitwise_and(pm,scratch[y0:y1,x0:x1]);before=cv2.countNonZero(original);after=cv2.countNonZero(clipped);data['total_pixels']+=before;data['removed_pixels']+=before-after
 return scratch
def install(base):
 import core.module_d_state.cnn_synthesizer as original
 namespace=dict(vars(original));namespace.update(prepare_visibility=prepare,visible_mask=clipped_mask,crop_facelet=base._native_crop_with_identical_gates,prepare_patch=base._b_prepare_patch)
 source=textwrap.dedent(inspect.getsource(original.CNNSynthesizer.process))
 source=source.replace('indices, patches = [], []','visibility = prepare_visibility(obs,self.K)\n    indices, patches = [], []')
 source=source.replace('crop_facelet(obs.image_bgr, obs.cube_mask, poly, obs.cube_bbox)','crop_facelet(obs.image_bgr, visible_mask(obs,visibility,positions[i],normals[i],poly), poly, obs.cube_bbox)')
 source=source.replace('colors, confidence, sigma = assign_cnn(probabilities, valid)','obs.surface_visibility_audit = dict(removed_pixels=visibility["removed_pixels"],total_pixels=visibility["total_pixels"])\n    obs.raw_facelet_probabilities = probabilities.copy()\n    colors, confidence, sigma = assign_cnn(probabilities, valid)')
 exec(compile(source,'<surface-depth-color-process>','exec'),namespace);body=namespace['process']
 def process(self,obs):
  self.predictor._pending_observation=obs
  return body(self,obs)
 base.process=types.MethodType(process,base);return base
