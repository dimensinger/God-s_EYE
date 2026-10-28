"""输出194帧逐贴片裁剪门控数据与掩膜，定位实际排除环节。"""
from experiments.non_ro_angle.run import *
from core.module_d_state.bitboard_synthesizer import AREA_FRAC_OF_BBOX,MIN_POLYGON_PIXELS
p=ROOT/'output/img2251_test_20261022';out=p/'non_ro_angle_experiment';d=pickle.load(open(p/'run_1/f194_data.pkl','rb'));record=next(r for r in map(json.loads,(p/'run_1/pose_results.jsonl').read_text().splitlines()) if r['frame_id']==194)
torch.set_num_threads(4);reader=VideoReader('/Users/tcy/Downloads/IMG_2251.MOV',color_conversion='lut');c=av.open('/Users/tcy/Downloads/IMG_2251.MOV')
for i,f in enumerate(c.decode(video=0)):
 if i==194:im=reader._display_frame(f);break
seg=YOLOCubeSegmenter(str(ROOT/'output/latest_original_assets_20261021/models/segmentation/seg_best_edition3.pt'),conf_threshold=.1,imgsz=1280,device='cpu');obs=FrameObservation(194,im,cv2.cvtColor(im,cv2.COLOR_BGR2GRAY));seg.process(obs);mask=obs.cube_mask
box=record['effective_record']['locator_box_xyxy'];bboxarea=(box[2]-box[0])*(box[3]-box[1]);K=np.array(json.loads((p/'run_1/camera.json').read_text())['K']);args=('z',*d['angle_grid_contract']['raw_theta_deg']);ps=positions(*args);uv=axes(*args);mapping=d['angle_grid_contract']['source_index_for_normalized_grid'];canvas=im.copy();rows=[]
for j in range(27,36):
 i=mapping[j];poly=project_facelet_polygon(ps[i],uv[i,0],uv[i,1],d['rvec'],d['tvec'],K);pi=poly.astype(np.int32);x,y,w,h=cv2.boundingRect(pi);pm=np.zeros(mask.shape,np.uint8);cv2.fillPoly(pm,[pi],255);valid=cv2.bitwise_and(pm,mask);area=cv2.countNonZero(valid);polyarea=cv2.countNonZero(pm);cx,cy=poly.mean(axis=0).astype(int);eroded=cv2.countNonZero(cv2.erode(valid,np.ones((3,3),np.uint8)))
 fail=[]
 if w<8 or h<8:fail.append('bounding_box_min8')
 if area<25 or area<.15*polyarea:fail.append('mask_area_25_or_15percent')
 if area<AREA_FRAC_OF_BBOX*bboxarea:fail.append('bbox_area_fraction')
 if mask[cy,cx]==0:fail.append('center_outside_segmentation')
 if eroded<MIN_POLYGON_PIXELS:fail.append('eroded_support')
 rows.append(dict(saved_index=j,raw_index=i,polygon_pixels=polyarea,masked_pixels=area,coverage=area/polyarea,center_mask=int(mask[cy,cx]),eroded_pixels=eroded,required_bbox_area=AREA_FRAC_OF_BBOX*bboxarea,min_eroded=MIN_POLYGON_PIXELS,failed=fail))
 cv2.polylines(canvas,[pi],True,(255,255,255),1);cv2.putText(canvas,str(j),(cx,cy),cv2.FONT_HERSHEY_SIMPLEX,.35,(255,255,255),1)
contours,_=cv2.findContours(mask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE);cv2.drawContours(canvas,contours,-1,(255,0,255),2);x1,y1,x2,y2=record['effective_record']['roi_xyxy'];cv2.imwrite(str(out/'f194_segmentation.png'),mask);cv2.imwrite(str(out/'f194_crop_support.jpg'),cv2.resize(canvas[y1:y2,x1:x2],None,fx=2,fy=2));(out/'f194_crop_gates.json').write_text(json.dumps(rows,indent=2));print(json.dumps(rows,indent=2))
import core.module_d_state.cnn_synthesizer as synth
cnn=ColorCNNRuntime();synth.AREA_FRAC_OF_BBOX=.0075;trial=[]
for j in range(27,36):
 i=mapping[j];poly=project_facelet_polygon(ps[i],uv[i,0],uv[i,1],d['rvec'],d['tvec'],K);crop=synth.crop_facelet(im,mask,poly,(box[0],box[1],box[2]-box[0],box[3]-box[1]));item=dict(saved_index=j,raw_index=i,crop_pass=crop is not None)
 if crop:
  bgr,patchmask,_=crop;probs=cnn.predict(np.stack([prepare_patch(bgr,patchmask)]))[0];cid=int(probs.argmax());item.update(prediction=cid,confidence=float(probs[cid]),probabilities=probs.tolist(),allow_new_non_ro=cid in (0,1,2,3));cv2.imwrite(str(out/f'f194_saved{j}_area075_crop.png'),bgr)
 trial.append(item)
(out/'f194_area075_trial.json').write_text(json.dumps(trial,indent=2));print('AREA TRIAL',json.dumps(trial))
