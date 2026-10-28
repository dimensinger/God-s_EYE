"""Freeze reviewed frames and produce four training-compatible additions on D:."""
import os,sys,json,uuid,time,hashlib,shutil,zipfile,tempfile
from datetime import datetime
from zoneinfo import ZoneInfo
from pathlib import Path
reqpath=Path(sys.argv[1]);req=json.loads(reqpath.read_text());root=Path(req['root']);os.environ['GODSEYE_STUDIO_PROJECT']=str(root)
import backend as B
import numpy as np,cv2
B.load_project(root);review=req['review'];meta=json.loads((root/'project.json').read_text());split=req.get('split','unassigned');split='val' if split=='validation' else split
if split not in ('train','val','test','unassigned'):raise ValueError('导出用途无效')
video_sha=meta.get('video_sha256')
if not video_sha:
 digest=hashlib.sha256()
 with Path(meta['video']).open('rb') as f:
  for part in iter(lambda:f.read(1024*1024),b''):digest.update(part)
 video_sha=digest.hexdigest()
source_group=meta.get('source_group') or video_sha
target=Path(req['export_root']);target.mkdir(parents=True,exist_ok=True);registry=target/'source_splits.json';groups=json.loads(registry.read_text()) if registry.exists() else {}
if split!='unassigned':
 for group_key in (video_sha,'source:'+source_group):
  if group_key in groups and groups[group_key]!=split:raise ValueError('同一视频来源已分配给 '+groups[group_key]+'；禁止跨训练/验证/测试集导出')
 for group_key in (video_sha,'source:'+source_group):groups[group_key]=split
 B.write(registry,groups)
batch=('QA_DO_NOT_TRAIN_' if req.get('qa_only') else '')+root.name+'_'+datetime.now(ZoneInfo('Asia/Shanghai')).strftime('%Y%m%d_%H%M%S')+'_'+uuid.uuid4().hex[:6];out=target/batch;out.mkdir();started=time.perf_counter();manifests={k:[] for k in ('bbox','keypoints','segmentation','color')};excluded=[];audit=[]
for task in manifests:(out/task/'images').mkdir(parents=True);(out/task/'labels').mkdir()
(out/'segmentation/masks').mkdir()
if {int(f['id']) for f in review['frames']}!=set(B.FRAMES):raise ValueError('审核快照帧集合不等于AFE选中集合')
selected_frames=[f for f in review['frames'] if not f.get('discarded') and not f.get('dirty') and f.get('poseConfirmed') and all(f.get('approved',{}).get(k) for k in ('bbox','points','mask','color')) and (f.get('passedAt') or not f.get('reviewStep'))]
if not selected_frames:raise ValueError('尚无完全确认的帧，请先完成一帧审核')
scratch=tempfile.TemporaryDirectory(prefix='godseye_training_export_')
B.write(out/'provenance.json',dict(project_id=root.name,video_sha256=video_sha,source_group=source_group,frame_ids=[f['id'] for f in selected_frames],frames=selected_frames))

def write_png(rel,image):
 p=out/rel;p.parent.mkdir(parents=True,exist_ok=True)
 if not cv2.imwrite(str(p),image):raise IOError(str(p))
def row(task,fid,rel,**extra):
 f=next(f for f in selected_frames if int(f['id'])==fid);auto=f.get('autoReview') or {};history=f.get('history',[]);after=history[1+max((i for i,h in enumerate(history) if h.get('action')=='codex_auto_pass'),default=-1):];human=any(h.get('action') in ('final_six_panel_confirmation','color_confirmation_complete') for h in after);touched=any(h.get('action') not in ('codex_initial_review','codex_auto_pass') for h in after)
 r=dict(review_source='human' if human or auto.get('decision')!='pass' else 'human_after_codex' if touched else 'codex_auto',auto_review=auto,frame_id=fid,image_path=rel,source_group=source_group,video_sha256=video_sha,split=split,qa_only=bool(req.get('qa_only')),**extra);manifests[task].append(r);return r
def merged_polygon(mask):
 contours,_=cv2.findContours(mask,cv2.RETR_LIST,cv2.CHAIN_APPROX_SIMPLE);polys=[c[:,0,:] for c in contours if len(c)>=3]
 if not polys:return None,0
 p=polys.pop(int(np.argmax([abs(cv2.contourArea(c)) for c in polys])))
 for q in polys:
  # A repeated bridge preserves disconnected surfaces/holes in the raster label.
  distances=np.sum((p[:,None].astype(float)-q[None].astype(float))**2,axis=2);a,b=np.unravel_index(np.argmin(distances),distances.shape);loop=np.roll(q,-b,axis=0);p=np.concatenate([p[:a+1],loop,loop[:1],p[a:]])
 reconstructed=np.zeros_like(mask);cv2.fillPoly(reconstructed,[p],255);err=int(np.count_nonzero((mask>0)!=(reconstructed>0)));return p,err
for i,f in enumerate(selected_frames):
 fid=int(f['id']);folder=Path(scratch.name)/str(fid);folder.mkdir();B.write(reqpath.parent/'progress.json',dict(status='running',stage='仅导出已确认训练数据',completed=i,total=len(selected_frames)))
 image,mask,record=B.edit_inputs(dict(frame=f),folder)
 base=B.FRAMES[fid]['record'];approved=f['approved'];status=dict(frame_id=fid,approved=approved,modified=f.get('modified',False),passed_unchanged=not f.get('modified',False) and any(approved.values()));audit.append(status)
 if approved.get('bbox'):
  rel=f'bbox/images/{fid}.png';write_png(rel,image);h,w=image.shape[:2];x0,y0,x1,y1=f['bbox'];(out/f'bbox/labels/{fid}.txt').write_text('0 '+' '.join(map(str,[(x0+x1)/2/w,(y0+y1)/2/h,(x1-x0)/w,(y1-y0)/h]))+'\n');row('bbox',fid,rel,bbox_xyxy=f['bbox'])
 if approved.get('points'):
  lo=np.array(record['roi_xyxy'][:2]);hi=np.array(record['roi_xyxy'][2:]);xy=np.asarray([p['xy_full'] for p in record['points']]).reshape(-1,2);norm=(xy-lo)/(hi-lo);classes=[0 if p['kind']=='center' else 1 for p in record['points']]
  try:
   from dataset_loaders import point_targets
   point_targets(norm,np.asarray(classes),80,2)
   rel=f'keypoints/images/{fid}.png';write_png(rel,B.F.crop_resize(image,lo,hi,320));(out/f'keypoints/labels/{fid}.txt').write_text(''.join(f'{c} {p[0]} {p[1]} 0.01875 0.01875\n' for c,p in zip(classes,norm)));row('keypoints',fid,rel,points_norm=norm.tolist(),classes=classes,crop_side_original_px=int(hi[0]-lo[0]),roi_xyxy=record['roi_xyxy'])
  except ValueError as e:excluded.append(dict(frame=fid,task='keypoints',reason=str(e)))
 if approved.get('mask'):
  rel=f'segmentation/images/{fid}.png';mp=f'segmentation/masks/{fid}.png';write_png(rel,image);write_png(mp,mask);polygon,err=merged_polygon(mask)
  # Native pixel mask is authoritative. Polygon approximation is audited separately.
  if polygon is not None:
   h,w=mask.shape;norm=polygon/np.array([w,h]);(out/f'segmentation/labels/{fid}.txt').write_text('0 '+' '.join(map(str,norm.ravel()))+'\n')
  else:(out/f'segmentation/labels/{fid}.txt').write_text('')
  row('segmentation',fid,rel,mask_path=mp,polygon_raster_difference_pixels=err,pixel_mask_authoritative=True)
 if approved.get('color') and f.get('poseConfirmed') and not f.get('dirty') and all(approved.get(k) for k in ('bbox','points','mask')) and f.get('actualResult'):
  from manual_color_export import extract
  job=f['actualResult']['job'];saved=root/f'frames/{fid}/revisions/{job}';pose=json.loads((saved/'pose.json').read_text());selected=int(f.get('selectedCandidate',0))
  samples,absent=extract(B,image,mask,record,pose['result'],selected,f)
  for slot,patch,crop_info in samples:
   color=f['colors'][str(slot)];label='WYGBRO?'.index(color);rgba=np.rint(np.clip(patch,0,1)*255).astype(np.uint8);rel=f'color/images/{fid}_{slot}.png';write_png(rel,rgba.transpose(1,2,0)[:,:,[2,1,0,3]]);row('color',fid,rel,frame_index=i,region_id=f'{video_sha[:12]}_{fid}_{slot}',raw_slot=slot,label=label,color=['white','yellow','green','blue','red','orange','uncertain'][label],tensor_uint8_sha256=hashlib.sha256(rgba.tobytes()).hexdigest(),**crop_info)
  if absent:excluded.append(dict(frame=fid,task='color',reason='zero_valid_pixels',slots=[str(v['slot']) for v in absent],details=absent))

 for task,key in [('bbox','bbox'),('keypoints','points'),('segmentation','mask'),('color','color')]:
  if not approved.get(key):excluded.append(dict(frame=fid,task=task,reason='尚未人工确认'))
for task,rows in manifests.items():
 (out/task/'manifest.jsonl').write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in rows),encoding='utf8');(out/task/'all.txt').write_text(''.join(str((out/r['image_path']).resolve())+'\n' for r in rows))
 for subset in ('train','val','test','unassigned'):(out/task/(subset+'.txt')).write_text(''.join(str((out/r['image_path']).resolve())+'\n' for r in rows if r['split']==subset))
 if task in ('bbox','segmentation'):
  (out/task/'data.yaml').write_text('path: '+str(out/task)+'\ntrain: train.txt\nval: val.txt\ntest: test.txt\nnames:\n  0: cube\n')
shutil.copyfile(Path(__file__).parent/'dataset_loaders.py',out/'dataset_loaders.py')
shutil.copyfile(Path(__file__).parent/'validate_training.py',out/'validate_training.py')
(out/'README.txt').write_text('GodsEye 已审核补充数据\n仅包含完全确认帧的训练数据。provenance.json保留对应人工决策与来源；不包含全视频审核备份。\n定位：原图+YOLO单类框；L192输入192。关键点：320方形ROI，0中心/1角点，neck_mild输出80格。\n分割：原图+像素mask为准；YOLO多轮廓连接标签另记光栅差异，使用多边形训练前须检查该差异。\n人工颜色导出：仅对已确认槽位，原mask与姿态可见区域相交后有像素即保留，不使用推理的朝向/面积/覆盖率/腐蚀/置信度筛选。零有效像素排除，?按不确定类训练。推理管线未变。\n颜色：RGBA64，alpha是mask，不可透明合成；W Y G B R O uncertain 共7类。\n运行 python dataset_loaders.py <导出目录> 可逐项读取全部数据并检查tensor。\n这是补充训练数据，不包含训练权重；旧冻结训练脚本的固定样本计数断言不能直接作为新增数据入口。\n请按来源视频分组；unassigned 不可直接加入训练/验证。训练参数由原训练流程决定。\n',encoding='utf8')
from dataset_loaders import ReviewedDataset
validation={}
for task in manifests:
 ds=ReviewedDataset(out,task);shapes=[]
 for i in range(len(ds)):
  tensors=ds[i][:-1]
  if not shapes:shapes=[list(t.shape) for t in tensors]
  if not all(bool(t.isfinite().all()) for t in tensors):raise ValueError('导出数据存在非有限值')
 validation[task]=dict(count=len(ds),tensor_shapes=shapes)
report=dict(project_id=root.name,source_group=video_sha,split=split,qa_only=bool(req.get('qa_only')),export_mode='training_only',color_export_policy='manual_nonzero_visible_pixels_v1',frame_count=len(selected_frames),afe_frame_count=len(B.FRAMES),counts={k:len(v) for k,v in manifests.items()},frames=audit,excluded=excluded,loader_validation=validation,seconds=time.perf_counter()-started)
B.write(out/'export_report.json',report)
scratch.cleanup()
zip_path=target/(batch+'.zip')
with zipfile.ZipFile(zip_path,'w',zipfile.ZIP_DEFLATED,compresslevel=1) as z:
 for p in out.rglob('*'):
  if p.is_file():z.write(p,str(p.relative_to(out)))
windows=str(out).replace('/mnt/d/','D:/')
B.write(reqpath.parent/'progress.json',dict(status='done',stage='导出完成',directory=windows,download='/download/'+zip_path.name,report=report))
