import os,sys,json,time,uuid,hashlib,threading,traceback,subprocess,copy
from pathlib import Path
P=Path(__file__).resolve().parent;G=P.parent;T=G/'test_1023';D=T/'diagnosis_13p24_20261024';B=T/'v3_20261024_13p24';R=T/'v3r2_20261024_13p24';S=T/'validation_20261023/source';TOOLS=S/'extensions/latest/tools'
os.sched_setaffinity(0,sorted(os.sched_getaffinity(0))[:max(1,int(os.environ.get('GODSEYE_CPU_LIMIT','16')))])
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMBA_NUM_THREADS'):os.environ[k]=os.environ.get('GODSEYE_THREADS','8')
sys.path[:0]=[str(R),str(TOOLS),str(S),str(S/'extensions/latest/angle/isolated_source'),str(T/'afe5_d50_20261023/model')]
from deployment import load_config,relocate,DEVICE
cfg=load_config();os.environ.update(YYF_LAYER_MODE='unwrapped',GODSEYE_TOP16_ASSETS=cfg['top16_assets'],GODSEYE_CUBE_POLISH_LIBRARY=cfg['cube_polish'],GODSEYE_NEW_PATHS_JSON=str(B/'run_config.json'))
import numpy as np,cv2,torch
cv2.setNumThreads(8);torch.set_num_threads(int(os.environ.get('GODSEYE_THREADS','8')));torch.set_num_interop_threads(1)
from core.pipeline.observation import FrameObservation
from core.module_a_detection.detector import apply_detection
from core.module_c_pose.pose_output import apply_pose
from core.pipeline.diagnostics import serializable
from core.shared.cube_model import facelet_positions_with_morphology,facelet_uv_axes_with_morphology,facelet_outward_normals_with_morphology,project_facelet_polygon
from extensions.latest.context_a import make_synthesizer
from robust_corrections import fix_colors
from surface_visibility import install as surface_install
from angle_grid_contract_unwrapped import AngleGridSynthesizer
from threadpoolctl import threadpool_limits
import l192_runtime as F
from gpu_runtime import install
install(F,DEVICE)
ROOT=Path(os.environ.get('GODSEYE_STUDIO_PROJECT',str(P/'projects/13p24_review')));ROOT.mkdir(parents=True,exist_ok=True)
WEB=P/'web';(WEB/'assets').mkdir(parents=True,exist_ok=True)
K=np.array(json.loads((D/'rigid_calibration_profile.json').read_text())['K'])
SIGMA=json.loads((D/'pose_refit_heldout/summary.json').read_text())['sigma_native']
MODEL=Path(relocate(json.loads((G/'color_generalization_20261025/SELECTED_FROZEN.json').read_text())['checkpoint']))
LOCK=threading.RLock();POSE=None;SYNTH=None;INNER=None;TOKEN=uuid.uuid4().hex
FRAMES={};JOBS={};CURRENT_POSES={}
def crop_mask(mask,roi):
 x0,y0,x1,y1=map(int,roi);out=np.zeros((y1-y0,x1-x0),np.uint8);h,w=mask.shape;ax,ay=max(x0,0),max(y0,0);bx,by=min(x1,w),min(y1,h)
 if bx>ax and by>ay:out[ay-y0:by-y0,ax-x0:bx-x0]=mask[ay:by,ax:bx]
 return cv2.resize(out,(320,320),interpolation=cv2.INTER_NEAREST)
def write(path,obj):
 path=Path(path);path.parent.mkdir(parents=True,exist_ok=True);tmp=path.with_name(path.name+'.tmp');tmp.write_text(json.dumps(serializable(obj),ensure_ascii=False,indent=2),encoding='utf8');os.replace(tmp,path)
def prepare():
 from d50_runtime.locator_runner import OVRunner
 import openvino as ov
 fine=OVRunner(str(T/'detector.xml'),size=320,rect=True,threads=4,precision='F',allow_new_shapes=True);fine.properties['ENABLE_HYPER_THREADING']=True
 core=ov.Core();pm,point=F.compile_graph(core,Path(cfg['keypoints']),4)
 records={r['frame_id']:r['record'] for r in map(json.loads,(D/'pose_refit_heldout/poses.jsonl').read_text().splitlines())}
 cache=np.load(json.loads((R/'cache_manifest.json').read_text())['path'],mmap_mode='r')
 samples=[]
 for fid in [0,211,547]:
  image=cache[fid].copy();h,w=image.shape[:2];old=records[fid];lo,hi=F.square_roi(old['locator_box_xyxy']);crop=F.crop_resize(image,lo,hi,int(hi[0]-lo[0]));result=fine.predict(crop)
  if result['selected_box_xyxy'] is None:raise RuntimeError('D50精细定位失败: '+str(fid))
  bbox=np.asarray(result['selected_box_xyxy'])+np.r_[lo,lo];bbox[[0,2]]=np.clip(bbox[[0,2]],0,w);bbox[[1,3]]=np.clip(bbox[[1,3]],0,h)
  lo,hi=F.square_roi(bbox);side=int(hi[0]-lo[0]);roi=np.r_[lo,hi].astype(int).tolist();crop=F.crop_resize(image,lo,hi,320);tensor=np.ascontiguousarray(crop[:,:,::-1].transpose(2,0,1),np.float32)/255
  point.infer({0:tensor[None]},share_inputs=True);a=np.asarray(point.get_output_tensor(0).data,np.float32)[0];b=np.asarray(point.get_output_tensor(1).data,np.float32)[0];heat,offset=(a,b) if a.shape[0]==2 else (b,a)
  points=[dict(kind=p['kind'],confidence=p['confidence'],xy_full=(lo+np.asarray(p['xy_norm'])*side).tolist(),crop_side_x=float(side),crop_side_y=float(side),crop_id=0) for p in F.decode_point(heat,offset)]
  points=F.deduplicate_points(points,2.);high=[p for p in points if p['confidence']>=.5];points=high if len(high)>=4 else points
  folder=ROOT/f'frames/{fid}';folder.mkdir(parents=True,exist_ok=True);cv2.imwrite(str(folder/'rgb.png'),image)
  mask=next(p for p in [B/'full_run/masks'/f'f{fid}.png',D/'pose_colors_surface/masks'/f'f{fid}.png'] if p.exists());imask=cv2.imread(str(mask),0);cv2.imwrite(str(folder/'original_mask.png'),imask)
  cv2.imwrite(str(WEB/'assets'/f'{fid}_full.png'),image);cv2.imwrite(str(WEB/'assets'/f'{fid}_rgb.png'),F.crop_resize(image,lo,hi,320));cv2.imwrite(str(WEB/'assets'/f'{fid}_mask_binary.png'),crop_mask(imask,roi))
  # Use an actual PNG even for the compatibility URL ending in .jpg.
  (WEB/'assets'/f'{fid}_full.jpg').write_bytes((WEB/'assets'/f'{fid}_full.png').read_bytes())
  rec=dict(frame_key=str(fid),image_size=[w,h],points=points,locator_box_xyxy=bbox.tolist(),roi_xyxy=roi,locator_confidence=result['selected_score'])
  sample=dict(id=fid,box=roi,size=[w,h],bbox=bbox.tolist(),points=[dict(x=(p['xy_full'][0]-lo[0])*320/side,y=(p['xy_full'][1]-lo[1])*320/side,kind=p['kind']) for p in points],polygons=[],original_colors={},timestamp_s=fid/60,box_model='D50',source='original decoded 13.24 cache')
  FRAMES[fid]=dict(sample=sample,record=rec,folder=folder);samples.append(sample);write(folder/'automatic.json',dict(record=rec,fine_detection=result,K=K.tolist(),mask_source=str(mask)))
 write(ROOT/'project.json',dict(video=cfg['video'],scramble=cfg['scramble'],K=K.tolist(),intrinsics_source=str(D/'rigid_calibration_profile.json'),color_model=str(MODEL),box_model=str(T/'detector.xml'),frame_ids=[s['id'] for s in samples],selection='three existing source frames for real single-frame integration; NOT AFE output',pixels='original decoded lossless cache'))
 (WEB/'assets/data.js').write_text('window.SAMPLES='+json.dumps(samples)+';',encoding='utf8');threadpool_limits(int(os.environ.get('GODSEYE_THREADS','8')))
 return samples
def pose_request(record):
 global POSE
 if POSE is None or POSE.poll() is not None:
  log=(P/'runtime').mkdir(exist_ok=True);log=(P/'runtime/pose_worker.log').open('a')
  POSE=subprocess.Popen([cfg['pose_python'],'-u',str(P/'pose_worker.py')],stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=log,text=True,bufsize=1)
 POSE.stdin.write(json.dumps((dict(command='initialize') if record is None else dict(record=record,K=K.tolist(),sigma_native=SIGMA)))+'\n');POSE.stdin.flush();line=POSE.stdout.readline()
 if not line:raise RuntimeError('姿态进程退出，请查看 runtime/pose_worker.log')
 answer=json.loads(line)
 if not answer['ok']:raise RuntimeError(answer['error'])
 return answer['result']

def load_project(root):
 global ROOT,K,SYNTH,INNER
 root=Path(root).resolve();base=(P/'projects').resolve()
 if root.parent!=base:raise ValueError('项目路径无效')
 meta=json.loads((root/'project.json').read_text())
 with LOCK:
  ROOT=root;K=np.asarray(meta['K'],float);SYNTH=None;INNER=None;FRAMES.clear();CURRENT_POSES.clear()
  samples=json.loads((root/'samples.json').read_text()) if (root/'samples.json').exists() else [json.loads((root/f'frames/{i}/automatic.json').read_text()) for i in []]
  if not samples:
   samples=json.loads((WEB/'assets/data.js').read_text().split('=',1)[1].rstrip(';'))
  for s in samples:FRAMES[int(s['id'])]=dict(sample=s,record=json.loads((root/f"frames/{s['id']}/automatic.json").read_text())['record'],folder=root/f"frames/{s['id']}")
 return meta,samples
def edit_inputs(payload,out):
 f=payload['frame'];fid=int(f['id']);item=FRAMES[fid];s=item['sample'];image=cv2.imread(str(item['folder']/'rgb.png'));h,w=image.shape[:2]
 bbox=np.asarray(f['bbox'],float)
 if bbox.shape!=(4,) or not np.isfinite(bbox).all() or not(0<=bbox[0]<bbox[2]<=w and 0<=bbox[1]<bbox[3]<=h):raise ValueError('精确框坐标无效')
 lo,hi=F.square_roi(bbox);side=float(hi[0]-lo[0]);display=np.array(s['box']);display_side=float(display[2]-display[0]);points=[]
 if len(f['points'])>30:raise ValueError('点数过多，请检查重复点')
 for p in f['points']:
  if p['kind'] not in ('vertex','center'):raise ValueError('点类别无效')
  xy=display[:2]+np.array([p['x'],p['y']],float)*display_side/320
  if not np.isfinite(xy).all() or not(0<=xy[0]<w and 0<=xy[1]<h):raise ValueError('关键点在原图外')
  original=next((q for q in item['record']['points'] if q['kind']==p['kind'] and np.linalg.norm(np.asarray(q['xy_full'])-xy)<1e-6),None)
  points.append(dict(kind=p['kind'],xy_full=xy.tolist(),confidence=float(original['confidence']) if original else 1.,manually_edited=original is None,crop_side_x=side,crop_side_y=side,crop_id=0))
 mask=cv2.imread(str(item['folder']/'original_mask.png'),0)
 for stroke in f.get('strokes',[]):
  pts=np.rint([display[:2]+np.array(p)*display_side/320 for p in stroke['xy']]).astype(np.int32);width=max(1,int(stroke['size']*display_side/320));fill=255 if stroke['mode']=='paint' else 0
  cv2.polylines(mask,[pts],False,fill,thickness=width)
  for x,y in pts:cv2.circle(mask,(int(x),int(y)),max(1,width//2),fill,-1)
 cv2.imwrite(str(out/'mask.png'),mask)
 record=dict(frame_key=str(fid),image_size=[w,h],points=points,locator_box_xyxy=bbox.tolist(),roi_xyxy=np.r_[lo,hi].tolist(),locator_confidence=1.)
 write(out/'input.json',dict(frame=f,record=record,K=K.tolist(),display_crop=s['box'],revision=f['revision']))
 return image,np.array(mask),record
def project_candidate(c,s):
 pos=facelet_positions_with_morphology(c['axis'],c['theta1_deg'],c['theta2_deg']);uv=facelet_uv_axes_with_morphology(c['axis'],c['theta1_deg'],c['theta2_deg']);norm=facelet_outward_normals_with_morphology(c['axis'],c['theta1_deg'],c['theta2_deg']);rv=np.array(c['rvec']);tv=np.array(c['tvec']);rot=cv2.Rodrigues(rv)[0];camera=(pos@rot.T)+tv.reshape(3);n=norm@rot.T;front=np.sum(n*camera,axis=1)<0;polys=[];box=s['box'];side=box[2]-box[0]
 for i in np.flatnonzero(front):
  poly=project_facelet_polygon(pos[i],uv[i,0],uv[i,1],rv,tv,K)
  if np.isfinite(poly).all():polys.append(dict(id=str(i),xy=((poly-np.array(box[:2]))*320/side).tolist()))
 return polys
def colors(image,mask,record,result,selected,out):
 global SYNTH,INNER
 if SYNTH is None:
  INNER=make_synthesizer(K,MODEL,expected_sha256=hashlib.sha256(MODEL.read_bytes()).hexdigest());SYNTH=AngleGridSynthesizer(fix_colors(surface_install(INNER)))
 obs=FrameObservation(int(record['frame_key']),image,cv2.cvtColor(image,cv2.COLOR_BGR2GRAY));apply_detection(obs,record)
 single=copy.deepcopy(result);single['prediction']['candidates']=[single['prediction']['candidates'][selected]];apply_pose(obs,single);obs.cube_mask=mask
 cand=single['prediction']['candidates'][0];desc=result['diagnostics']['candidates'][selected];active=cand.get('model_selection',{}).get('active_layers',[6,7]);obs.unreliable_layers={name for i,name in enumerate(['U','D']) if not desc['corner_count_per_layer'][i] and i+6 in active};obs.pose_reliability=dict(reliable=True,reason='human_review_pending');obs.effective_point_count_for_search=len(record['points'])
 INNER.predictor.last_patches=None;SYNTH.process(obs)
 raw=np.asarray(obs.colors_array).copy();mapping=obs.angle_grid_contract['source_index_for_normalized_grid'];raw[mapping]=obs.colors_array
 probs=np.asarray(getattr(obs,'raw_facelet_probabilities',np.zeros((54,7))))
 if INNER.predictor.last_patches is not None:np.save(out/'color_inputs.npy',INNER.predictor.last_patches)
 patch_slots=np.flatnonzero(np.sum(probs,axis=1)>0).tolist()
 if INNER.predictor.last_patches is not None and len(patch_slots)!=len(INNER.predictor.last_patches):raise ValueError('颜色输入与面片索引数量不一致')
 output=dict(colors_array=obs.colors_array,raw_colors=raw.tolist(),patch_raw_slots=patch_slots,facelet_confidences=obs.facelet_confidences,raw_probabilities=probs,angle_grid_contract=obs.angle_grid_contract,color_model=str(MODEL));write(out/'color.json',output)
 return {str(i):'WYGBRO??'[int(v)] for i,v in enumerate(raw)},serializable(output)
def process(payload,job):
 with LOCK:
  start=time.perf_counter();fid=int(payload['frame']['id']);out=FRAMES[fid]['folder']/'revisions'/job;out.mkdir(parents=True)
  image,mask,record=edit_inputs(payload,out);JOBS[job]['stage']='真实姿态求解（首次加载较慢）';pose=pose_request(record);write(out/'pose.json',pose);candidates=pose['result']['prediction']['candidates']
  if not candidates:raise ValueError('未找到候选')
  s=FRAMES[fid]['sample'];views=[dict(index=i,rank=i+1,polygons=project_candidate(c,s),parameters=c) for i,c in enumerate(candidates)]
  JOBS[job]['stage']='真实颜色识别';tick=time.perf_counter();pred,details=colors(image,mask,record,pose['result'],0,out)
  CURRENT_POSES[job]=dict(record=record,result=pose['result'],folder=out,fid=fid)
  rb=np.array(record['roi_xyxy'],int);prefix=s.get('asset_prefix','');roi_url=f'assets/{prefix}{fid}_roi_{job}.png';cv2.imwrite(str(WEB/roi_url),F.crop_resize(image,rb[:2],rb[2:],320))
  result=dict(frame_id=fid,revision=payload['frame']['revision'],job=job,polygons=views[0]['polygons'],colors=pred,candidates=views,selected=0,roi_url=roi_url,pose_seconds=pose['total_seconds'],color_seconds=time.perf_counter()-tick,total_seconds=time.perf_counter()-start,actual_inference=True,model_selection=pose['model_selection'],input_signature=hashlib.sha256(json.dumps(payload['frame'],sort_keys=True).encode()).hexdigest())
  write(out/'response.json',result);return result
def select_candidate(payload,job):
 with LOCK:
  key=payload['pose_job']
  if key not in CURRENT_POSES:
   if len(key)!=32 or any(c not in '0123456789abcdef' for c in key):raise ValueError('姿态版本无效')
   dirs=list((ROOT/'frames').glob('*/revisions/'+key))
   if len(dirs)!=1:raise ValueError('找不到该版本的姿态缓存，请重新计算')
   folder=dirs[0];inp=json.loads((folder/'input.json').read_text());pose=json.loads((folder/'pose.json').read_text());CURRENT_POSES[key]=dict(record=inp['record'],result=pose['result'],folder=folder,fid=int(inp['record']['frame_key']))
  old=CURRENT_POSES[key];i=int(payload['index']);out=old['folder']/f'candidate_{i}';out.mkdir(exist_ok=True)
  if not 0<=i<len(old['result']['prediction']['candidates']):raise ValueError('无此候选')
  image=cv2.imread(str(FRAMES[old['fid']]['folder']/'rgb.png'));mask=cv2.imread(str(old['folder']/'mask.png'),0);start=time.perf_counter();pred,_=colors(image,mask,old['record'],old['result'],i,out)
  return dict(colors=pred,polygons=project_candidate(old['result']['prediction']['candidates'][i],FRAMES[old['fid']]['sample']),selected=i,color_seconds=time.perf_counter()-start,actual_inference=True)
def start_job(payload,func=process):
 job=uuid.uuid4().hex;JOBS[job]=dict(status='running',stage='排队等待',started=time.time())
 def work():
  try:JOBS[job].update(status='done',result=func(payload,job),stage='完成')
  except Exception:JOBS[job].update(status='error',error=traceback.format_exc(),stage='失败');write(P/'runtime'/f'error_{job}.json',JOBS[job])
 threading.Thread(target=work,daemon=True).start();return job
