"""缓存实际颜色输入及原始概率，独立验证旧D输出，供无重跑姿态的颜色实验。"""
import sys,os,json,pickle,hashlib
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];sys.path[:0]=[str(ROOT),str(ROOT/'extensions/latest/tools')]
os.environ.setdefault('YOLO_CONFIG_DIR','/tmp/godseye-recovery-yolo');os.environ.setdefault('ORT_DISABLE_TELEMETRY','1')
import numpy as np,cv2,av,torch
from core.shared.video_reader import VideoReader
from core.shared.cube_model import facelet_positions_with_morphology as positions,facelet_uv_axes_with_morphology as axes,facelet_outward_normals_with_morphology as normals,LAYER_FACELETS,AXIS_MAP
from core.module_d_state import cnn_synthesizer as synth
from core.module_d_state.cnn_runtime import ColorCNNRuntime,prepare_patch
from core.pipeline.observation import FrameObservation
from segmenter_unletterbox import YOLOCubeSegmenter

def main():
 torch.set_num_threads(4);torch.set_num_interop_threads(1)
 p=ROOT/'output/img2251_test_20261022';out=p/'color_recovery_cache_v2';out.mkdir(exist_ok=False);(out/'patches').mkdir()
 ts={r['frame_id']:r for r in map(json.loads,(p/'run_1/frame_timings.jsonl').read_text().splitlines())};rs={r['frame_id']:r for r in map(json.loads,(p/'run_1/pose_results.jsonl').read_text().splitlines())};K=np.array(json.loads((p/'run_1/camera.json').read_text())['K'])
 seg=YOLOCubeSegmenter(str(ROOT/'output/latest_original_assets_20261021/models/segmentation/seg_best_edition3.pt'),conf_threshold=.1,imgsz=1280,device='cpu');cnn=ColorCNNRuntime();vr=VideoReader('/Users/tcy/Downloads/IMG_2251.MOV',color_conversion='lut');c=av.open('/Users/tcy/Downloads/IMG_2251.MOV');output=[];parity=[]
 for fid,f in enumerate(c.decode(video=0)):
  t=ts[fid];r=rs[fid];contract=r.get('angle_grid_contract')
  if not contract or t.get('segmentation_mask') is None:continue
  pred=r['prediction']['prediction']['candidates'][0];rv=np.array(pred['rvec']).reshape(3,1);tv=np.array(pred['tvec']).reshape(3,1)
  pf=p/f'run_1/f{fid}_data.pkl'
  if pf.exists():
   d=pickle.load(open(pf,'rb'));rv=d['rvec'];tv=d['tvec']
  im=vr._display_frame(f);assert hashlib.sha256(im.tobytes()).hexdigest()==t['bgr_sha256'];box=r['effective_record']['locator_box_xyxy'];box=tuple(int(v) for v in (box[0],box[1],box[2]-box[0],box[3]-box[1]));obs=FrameObservation(fid,im,cv2.cvtColor(im,cv2.COLOR_BGR2GRAY),cube_bbox=box);seg.process(obs);assert hashlib.sha256(obs.cube_mask.tobytes()).hexdigest()==t['segmentation_mask']['sha256']
  aa=('z',*contract['raw_theta_deg']);ps=positions(*aa);uv=axes(*aa);R=cv2.Rodrigues(rv)[0];pc=ps@R.T+tv.reshape(1,3);cos=np.sum((normals(*aa)@R.T)*(-pc/np.linalg.norm(pc,axis=1,keepdims=True)),axis=1)
  top=next(q for q in r['prediction']['diagnostics']['candidates'] if q['rank']==1);blocked=set()
  for layer,count in zip(AXIS_MAP['z'],top['corner_count_per_layer']):
   if not count:blocked.update(LAYER_FACELETS[layer])
  idx=[];patches=[];masked=[];strict=[];stats=[];cropdict={}
  for i in range(54):
   if cos[i]<=.05 or i in blocked:continue
   poly=synth.project_facelet_polygon(ps[i],uv[i,0],uv[i,1],rv,tv,K)
   synth.AREA_FRAC_OF_BBOX=.01;old=synth.crop_facelet(im,obs.cube_mask,poly,box)
   synth.AREA_FRAC_OF_BBOX=.0075;crop=synth.crop_facelet(im,obs.cube_mask,poly,box);synth.AREA_FRAC_OF_BBOX=.01
   if crop is None:continue
   bgr,mask,_=crop;idx.append(i);strict.append(old is not None);patches.append(prepare_patch(bgr,mask));exclusive=cv2.bitwise_and(bgr,bgr,mask=mask);masked.append(prepare_patch(exclusive,mask));cropdict[f'bgr_{i}']=bgr;cropdict[f'mask_{i}']=mask
   support=cv2.erode(mask,np.ones((3,3),np.uint8))>0
   if support.sum()<5:support=mask>0
   hsv=cv2.cvtColor(bgr,cv2.COLOR_BGR2HSV);lab=cv2.cvtColor(bgr,cv2.COLOR_BGR2LAB)
   stats.append(dict(raw_index=i,cosine=float(cos[i]),pixels=int(support.sum()),hsv_median=np.median(hsv[support],axis=0).tolist(),lab_median=np.median(lab[support],axis=0).tolist(),bgr_median=np.median(bgr[support],axis=0).tolist()))
  probs=np.zeros((54,7),np.float32);probs_masked=probs.copy();valid=np.zeros(54,bool);valid[idx]=strict
  if idx:probs[idx]=cnn.predict(np.stack(patches));probs_masked[idx]=cnn.predict(np.stack(masked))
  colors,_,_=synth.assign_cnn(probs,valid);expected=contract['raw_colors_array'];equal=colors==expected;parity.append(dict(frame=fid,equal=equal,mismatches=[i for i in range(54) if colors[i]!=expected[i]]))
  row=dict(frame=fid,originally_accepted=t['accepted'],reason=t['failure_reason'],indices=idx,strict=strict,probabilities=probs.tolist(),masked_probabilities=probs_masked.tolist(),statistics=stats,source_index_for_normalized_grid=contract['source_index_for_normalized_grid'],original_raw_colors=expected)
  np.savez_compressed(out/'patches'/f'f{fid:06d}.npz',**cropdict);output.append(row)
  if len(output)%50==0:print('cached',len(output),'frame',fid,'parity failures',sum(not x['equal'] for x in parity),flush=True)
 (out/'observations.json').write_text(json.dumps(output));(out/'parity.json').write_text(json.dumps(parity,indent=2));print('DONE',len(output),'parity failures',sum(not x['equal'] for x in parity),flush=True)
if __name__=='__main__':main()
