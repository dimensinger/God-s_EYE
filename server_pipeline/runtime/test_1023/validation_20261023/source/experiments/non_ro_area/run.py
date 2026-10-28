"""全视频缓存对照：只放宽非红橙面积比例，原有观测保持不变。"""
import sys,json,pickle,hashlib
from pathlib import Path
import numpy as np,cv2,av,torch
ROOT=Path(__file__).resolve().parents[2];sys.path[:0]=[str(ROOT),str(ROOT/'extensions/latest/tools')]
from core.shared.video_reader import VideoReader
from core.shared.cube_model import facelet_positions_with_morphology as positions,facelet_uv_axes_with_morphology as axes,facelet_outward_normals_with_morphology as normals,LAYER_FACELETS,AXIS_MAP
from core.module_d_state.cnn_synthesizer import crop_facelet,project_facelet_polygon
import core.module_d_state.cnn_synthesizer as synth
from core.module_d_state.cnn_runtime import ColorCNNRuntime,prepare_patch
from core.pipeline.observation import FrameObservation
from segmenter_unletterbox import YOLOCubeSegmenter
from experiments.red_orange_ambiguity.run import orientations,mod,base
from core.temporal.beam_core.solver import scramble_to_s0
from core.temporal.engine.cube_state import CubeStateEngine

def main():
 torch.set_num_threads(4);torch.set_num_interop_threads(1)
 p=ROOT/'output/img2251_test_20261022';out=p/'non_ro_area_experiment';out.mkdir(exist_ok=False)
 timing={r['frame_id']:r for r in map(json.loads,(p/'run_1/frame_timings.jsonl').read_text().splitlines())}
 records={r['frame_id']:r for r in map(json.loads,(p/'run_1/pose_results.jsonl').read_text().splitlines())};data={};selected={}
 for f,t in timing.items():
  if not t['accepted']:continue
  d=pickle.load(open(p/f'run_1/f{f}_data.pkl','rb'));data[f]=d
  a=('z',*d['angle_grid_contract']['raw_theta_deg']);ps=positions(*a);uv=axes(*a);R=cv2.Rodrigues(d['rvec'])[0];pc=ps@R.T+d['tvec'].reshape(1,3);cos=np.sum((normals(*a)@R.T)*(-pc/np.linalg.norm(pc,axis=1,keepdims=True)),axis=1)
  diag=next(x for x in records[f]['prediction']['diagnostics']['candidates'] if x['rank']==1);blocked=set()
  for layer,count in zip(AXIS_MAP['z'],diag['corner_count_per_layer']):
   if not count:blocked.update(LAYER_FACELETS[layer])
  new=[i for i in range(54) if cos[i]>.05 and i not in blocked]
  if new or f==194:selected[f]=(ps,uv,cos,new,blocked)
 print('frames requiring resampling',len(selected),flush=True)
 seg=YOLOCubeSegmenter(str(ROOT/'output/latest_original_assets_20261021/models/segmentation/seg_best_edition3.pt'),conf_threshold=.1,imgsz=1280,device='cpu');cnn=ColorCNNRuntime();reader=VideoReader('/Users/tcy/Downloads/IMG_2251.MOV',color_conversion='lut');container=av.open('/Users/tcy/Downloads/IMG_2251.MOV');K=np.array(json.loads((p/'run_1/camera.json').read_text())['K']);audit=[];changes=[]
 for f,frame in enumerate(container.decode(video=0)):
  if f not in selected:continue
  im=reader._display_frame(frame);assert hashlib.sha256(im.tobytes()).hexdigest()==timing[f]['bgr_sha256'];d=data[f];ps,uv,cos,new,blocked=selected[f];box=records[f]['effective_record']['locator_box_xyxy'];box=(box[0],box[1],box[2]-box[0],box[3]-box[1]);obs=FrameObservation(f,im,cv2.cvtColor(im,cv2.COLOR_BGR2GRAY),cube_bbox=box);seg.process(obs)
  assert hashlib.sha256(obs.cube_mask.tobytes()).hexdigest()==timing[f]['segmentation_mask']['sha256'],f
  mapping=d['angle_grid_contract']['source_index_for_normalized_grid'];raw_to_saved=np.argsort(mapping);indices=new; additions=[]
  for i in indices:
   j=int(raw_to_saved[i])
   if d['colors_array'][j]!=7:continue
   poly=project_facelet_polygon(ps[i],uv[i,0],uv[i,1],d['rvec'],d['tvec'],K)
   synth.AREA_FRAC_OF_BBOX=.01
   if crop_facelet(im,obs.cube_mask,poly,box) is not None:continue
   synth.AREA_FRAC_OF_BBOX=.0075
   crop=crop_facelet(im,obs.cube_mask,poly,box)
   synth.AREA_FRAC_OF_BBOX=.01
   if crop is None:continue
   bgr,mask,_=crop;probs=cnn.predict(np.stack([prepare_patch(bgr,mask)]))[0];cid=int(probs.argmax())
   r=dict(frame=f,raw_index=i,index=j,predicted=cid,probabilities=probs.tolist(),confidence=float(probs[cid]),allowed_non_ro=cid in (0,1,2,3));audit.append(r)
   if cid in (0,1,2,3):additions.append(r)
  for r in sorted(additions,key=lambda x:(-x['confidence'],x['index'])):
   colors=d['colors_array'];cid=r['predicted'];j=r['index']
   if colors.count(cid)<9:
    colors[j]=cid;changes.append(dict(frame=f,index=j,color=cid,confidence=r['confidence']))
  if len(data)>0 and f%50==0:print('resampled frame',f,flush=True)
 print('new observations',len(changes),flush=True)
 (out/'audit.json').write_text(json.dumps(audit,indent=2));(out/'changes.json').write_text(json.dumps(changes,indent=2))
 original=json.loads((p/'run_1/search_result.json').read_text());runtime=json.loads((p/'run_1/private_runtime_paths.json').read_text());tables=base.load_transition_tables(Path(runtime['table_dir']));initial=scramble_to_s0(json.loads((p/'input.json').read_text())['scramble'])
 targets={f:orientations(d['colors_array']) for f,d in data.items()};rejected=[f for f,t in targets.items() if not t];targets={f:t for f,t in targets.items() if t};mod.TARGETS=targets
 (out/'observations.json').write_text(json.dumps({f:d['colors_array'] for f,d in data.items()}))
 result=mod.search_observations(initial,0,[base.Observation(f,t[0]) for f,t in targets.items()],tables=tables,config=base.NoiseSearchConfig(**original['config']))
 (out/'result.json').write_text(json.dumps(result,default=lambda x:x.tolist()));c=result['candidates'][0];replay=base.replay_moves(initial,c['path']);assert np.array_equal(replay,c['colors']);summary=dict(new_facelets=len(changes),changed_frames=len(set(x['frame'] for x in changes)),raw_moves=len(c['path']),solved_facelets=int(sum(replay==np.array(CubeStateEngine.solved().get_all_facelets()))),moves_before190=sum(len(x['moves']) for x in c['trace'] if x['frame']<190),threshold_original=.01,threshold_new_non_ro=.0075,angle_threshold_unchanged=.05,rejected_center_layout_frames=rejected,observations=len(targets))
 (out/'summary.json').write_text(json.dumps(summary,indent=2));print(summary,flush=True)
if __name__=='__main__':main()
