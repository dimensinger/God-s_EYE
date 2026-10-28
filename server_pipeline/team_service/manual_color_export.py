"""Manual-training crop policy; never imported by the inference pipeline."""
import copy
import cv2,numpy as np

def extract(B,image,mask,record,result,selected,frame):
 from surface_visibility import prepare,clipped_mask
 from core.module_d_state import cnn_synthesizer as C
 from extensions.latest.context_a import REFERENCE,_module
 prep=_module('_manual_training_color_preprocess',REFERENCE/'inference_preprocess.py')
 obs=B.FrameObservation(int(record['frame_key']),image,cv2.cvtColor(image,cv2.COLOR_BGR2GRAY));B.apply_detection(obs,record)
 single=copy.deepcopy(result);single['prediction']['candidates']=[single['prediction']['candidates'][selected]];B.apply_pose(obs,single);obs.cube_mask=mask
 axis=obs.axis or 'z';positions=C.facelet_positions_with_morphology(axis,obs.theta1_deg,obs.theta2_deg);uv=C.facelet_uv_axes_with_morphology(axis,obs.theta1_deg,obs.theta2_deg);normals=C.facelet_outward_normals_with_morphology(axis,obs.theta1_deg,obs.theta2_deg);visibility=prepare(obs,B.K)
 samples=[];excluded=[];h,w=image.shape[:2]
 for slot in sorted(set(map(int,frame['colorReviewed']))):
  if not 0<=slot<54:raise ValueError('Invalid reviewed facelet slot')
  label=frame['colors'][str(slot)]
  if label not in 'WYGBRO?' or len(label)!=1:raise ValueError('Invalid manual color label')
  poly=C.project_facelet_polygon(positions[slot],uv[slot,0],uv[slot,1],obs.rvec,obs.tvec,B.K)
  if not np.isfinite(poly).all():raise ValueError('Nonfinite reviewed geometry')
  x,y,bw,bh=cv2.boundingRect(np.int32(poly));x0,y0,x1,y1=max(x,0),max(y,0),min(w,x+bw),min(h,y+bh)
  if x1<=x0 or y1<=y0:excluded.append(dict(slot=slot,valid_pixels=0,reason='zero_valid_pixels'));continue
  visible=clipped_mask(obs,visibility,positions[slot],normals[slot],poly);pm=np.zeros((y1-y0,x1-x0),np.uint8);cv2.fillPoly(pm,[np.int32(poly)-[x0,y0]],255);valid=cv2.bitwise_and(pm,visible[y0:y1,x0:x1]);area=cv2.countNonZero(valid)
  if not area:excluded.append(dict(slot=slot,valid_pixels=0,reason='zero_valid_pixels'));continue
  patch=prep.local_tensor(image[y0:y1,x0:x1,::-1],valid)
  info=dict(valid_native_pixels=area,source_crop_xyxy=[x0,y0,x1,y1],training_crop_policy='manual_nonzero_visible_pixels_v1',alpha_resampling='original_A_nearest')
  if not np.count_nonzero(patch[3]):
   # Export-only fallback: retain the footprint of nonempty source pixels.
   # RGB is still the exact A preprocessor result, and alpha remains binary.
   vh,vw=valid.shape
   if max(vh,vw)>128:
    scale=128/max(vh,vw);vw,vh=max(1,round(vw*scale)),max(1,round(vh*scale))
   scale=min(64/vw,64/vh);nw,nh=max(1,round(vw*scale)),max(1,round(vh*scale));px,py=(64-nw)//2,(64-nh)//2
   support=cv2.resize(valid.astype(np.float32),(nw,nh),interpolation=cv2.INTER_AREA)>0
   patch[3,py:py+nh,px:px+nw]=support.astype(np.float32)
   yy,xx=np.where(valid>0);info.update(alpha_resampling='nonempty_area_support_fallback',valid_source_pixels_xy=np.column_stack([xx+x0,yy+y0]).tolist())
  if not np.count_nonzero(patch[3]):raise ValueError('Unable to preserve nonempty source coverage')
  samples.append((slot,patch,info))
 return samples,excluded
