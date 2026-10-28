"""Stream video -> L192 ROI -> native AFE5 -> D50/points/mask -> own K -> pose/color."""
import os,sys,json,time,struct,subprocess,traceback,uuid
from pathlib import Path
request=json.loads(Path(sys.argv[1]).read_text());root=Path(request['root']);os.environ['GODSEYE_STUDIO_PROJECT']=str(root)
import backend as B
from search_storage import write_search_result
import numpy as np,cv2
sys.path.insert(0,str(B.T/'diagnosis_20261023/afe_source/extensions/latest/tools'))
from afe5_incremental import IncrementalAFE
from d50_runtime.locator_runner import OVRunner
import openvino as ov
from concurrent.futures import ThreadPoolExecutor,ProcessPoolExecutor
import multiprocessing
from parallel_frames import initialize,process_frame,ready,calibration_query
FRAME_POOL=None
ONLINE=None
BROKER=None
BROKER_DIR=None
SEGMENT_QUEUE=None
SEGMENT_FUTURE=None
SEGMENT_EXECUTOR=None
AUTO_SEARCH=bool(request.get('automatic_search',os.environ.get('GODSEYE_AUTO_SEARCH','0')=='1'))
WORKERS=int(os.environ.get('GODSEYE_FRAME_WORKERS','8'))
MAIN=Path(os.environ.get('GODSEYE_MEDIA_PYTHON',str(B.G.parent/'.media/bin/python')));started=time.perf_counter();stage_times={};samples=[];frames=[]
def progress(stage,**kw):B.write(root/'progress.json',dict(stage=stage,status='running',elapsed_seconds=time.perf_counter()-started,**kw))
def child(mode,*args):return subprocess.Popen([str(MAIN),'-u',str(B.P/'media_worker.py'),mode,*map(str,args)],stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=(root/(mode+'.log')).open('w'))
def exact_read(stream,n):
 parts=[]
 while n:
  p=stream.read(n)
  if not p:raise EOFError('视频解码进程提前退出，请查看 decode.log')
  parts.append(p);n-=len(p)
 return b''.join(parts)
def packet(proc):return json.loads(exact_read(proc.stdout,struct.unpack('<I',exact_read(proc.stdout,4))[0]))
def response_json(proc):
 while True:
  line=proc.stdout.readline()
  if not line:raise RuntimeError('分割进程退出，请查看 segment.log')
  try:return json.loads(line)
  except ValueError:
   with (root/'segment_stdout.log').open('ab') as log:log.write(line)
def base_frame(s):return dict(id=s['id'],bbox=s['bbox'],points=s['points'],strokes=[],colors={},colorReviewed=[],approved=dict(bbox=False,points=False,mask=False,color=False),pose='unreviewed',poseConfirmed=False,colorArchive=[],note='',revision=0,dirty=False,simulated=False,history=[],passedAt=None,modified=False)
def close_color_broker():
 global BROKER,BROKER_DIR
 if BROKER is None:return
 if BROKER.poll() is None and not (BROKER_DIR/'socket').exists():BROKER.terminate();BROKER.wait(timeout=30)
 if BROKER.poll() is None:
  from multiprocessing.connection import Client
  connection=Client(os.environ['GODSEYE_COLOR_BROKER'],family='AF_UNIX');connection.send(dict(close=True));connection.close();BROKER.wait(timeout=30)
 socket=BROKER_DIR/'socket'
 if socket.exists():socket.unlink()
 BROKER_DIR.rmdir();BROKER=None;BROKER_DIR=None

def stream_segmentation():
 tick=time.perf_counter();proc=child('segment_stream',B.cfg['seg_model'],root/'segmentation_detail.json')
 try:
  while True:
   group=SEGMENT_QUEUE.get()
   if group is None:break
   for future,item in group:future.result()
   proc.stdin.write((json.dumps([item for _,item in group])+'\n').encode());proc.stdin.flush();answer=response_json(proc)
   if not answer.get('ok'):raise RuntimeError('Streaming segmentation failed')
  proc.stdin.write(b'null\n');proc.stdin.flush();proc.stdin.close();code=proc.wait()
  if code:raise RuntimeError('Streaming segmentation failed; inspect segment_stream.log')
 finally:
  if proc.poll() is None:proc.terminate();proc.wait()
 return time.perf_counter()-tick

def main():
 global FRAME_POOL,BROKER,BROKER_DIR,SEGMENT_QUEUE,SEGMENT_FUTURE,SEGMENT_EXECUTOR
 if B.DEVICE=='cuda':
  import tempfile
  BROKER_DIR=Path(tempfile.mkdtemp(prefix='ge-color-'));os.environ['GODSEYE_COLOR_BROKER']=str(BROKER_DIR/'socket')
  from queue import Queue
  SEGMENT_QUEUE=Queue();SEGMENT_EXECUTOR=ThreadPoolExecutor(max_workers=1);SEGMENT_FUTURE=SEGMENT_EXECUTOR.submit(stream_segmentation)
  BROKER=subprocess.Popen([sys.executable,'-u',str(B.P/'color_broker.py'),os.environ['GODSEYE_COLOR_BROKER'],str(root/'color_batch_detail.json')],stdout=(root/'color_broker.log').open('w'),stderr=subprocess.STDOUT)
 FRAME_POOL=ProcessPoolExecutor(max_workers=WORKERS,mp_context=multiprocessing.get_context('spawn'),initializer=initialize,initargs=(str(root),max(1,8//WORKERS),True))
 for _ in range(WORKERS):FRAME_POOL.submit(ready)
 image_writer=ThreadPoolExecutor(max_workers=8);pending_images=[]
 def write_images(image,crop,folder,assets,fid):
  if not cv2.imwrite(str(folder/'rgb.png'),image):raise OSError('Cannot save RGB')
  if not cv2.imwrite(str(assets/f'{fid}_rgb.png'),crop):raise OSError('Cannot save ROI')
  for suffix in ('_full.png','_full.jpg'):os.link(folder/'rgb.png',assets/f'{fid}{suffix}')
 from cross_frame_models import Models
 progress('加载跨帧定位与关键点模型');models=Models();afe=IncrementalAFE('native');decoder=child('decode',request['video']);meta=packet(decoder);assets=B.WEB/'assets'/root.name;assets.mkdir(parents=True,exist_ok=True)
 B.write(root/'video_info.json',meta);selected=[];last=None;lastbox=None;tick=time.perf_counter();frontend_detail=dict(decoder_read=0.,color_conversion=0.,locator=0.,fine_points_and_save=0.,afe=0.)
 selected_pending=[];queued_ids=set();segmentation_pending=[]
 def save_selected_batch(group):
  fine_crops=[];lows=[]
  for fid,image,coarse,decision,stamp in group:
   lo,hi=B.F.square_roi(coarse);lows.append(lo);fine_crops.append(B.F.crop_resize(image,lo,hi,int(hi[0]-lo[0])))
  fine_results=models.fine_boxes(fine_crops);prepared=[]
  for item,fine_result,coarse_low in zip(group,fine_results,lows):
   fid,image,coarse,decision,stamp=item;folder=root/f'frames/{fid}';folder.mkdir(parents=True,exist_ok=True);errors=[];bbox=np.asarray(coarse,float)
   if fine_result['selected_box_xyxy'] is not None:bbox=np.asarray(fine_result['selected_box_xyxy'])+np.r_[coarse_low,coarse_low]
   else:errors.append('精细框未检出，保留粗框供人工修正')
   h,w=image.shape[:2];bbox[[0,2]]=np.clip(bbox[[0,2]],0,w);bbox[[1,3]]=np.clip(bbox[[1,3]],0,h);lo,hi=B.F.square_roi(bbox);side=int(hi[0]-lo[0]);roi=np.r_[lo,hi].tolist();crop=B.F.crop_resize(image,lo,hi,320)
   prepared.append((item,folder,errors,fine_result,bbox,h,w,lo,side,roi,crop))
  decoded=models.points([v[-1] for v in prepared])
  for values,raw_points in zip(prepared,decoded):
   item,folder,errors,fine_result,bbox,h,w,lo,side,roi,crop=values;fid,image,coarse,decision,stamp=item
   points=[dict(kind=p['kind'],confidence=p['confidence'],xy_full=(lo+np.asarray(p['xy_norm'])*side).tolist(),crop_side_x=side,crop_side_y=side,crop_id=0) for p in raw_points];points=B.F.deduplicate_points(points,2);high=[p for p in points if p['confidence']>=.5];points=high if len(high)>=4 else points
   rec=dict(frame_key=str(fid),image_size=[w,h],points=points,locator_box_xyxy=bbox.tolist(),roi_xyxy=roi,locator_confidence=fine_result.get('selected_score') or 0,coarse_box_xyxy=np.asarray(coarse).tolist())
   s=dict(id=fid,box=roi,size=[w,h],bbox=bbox.tolist(),points=[dict(x=(p['xy_full'][0]-lo[0])*320/side,y=(p['xy_full'][1]-lo[1])*320/side,kind=p['kind']) for p in points],polygons=[],original_colors={},timestamp_s=stamp,box_model='D50',source='AFE5 original video',asset_prefix=root.name+'/',errors=errors)
   image_future=image_writer.submit(write_images,image,crop,folder,assets,fid);pending_images.append(image_future)
   if SEGMENT_QUEUE is not None:
    segmentation_pending.append((image_future,dict(image=str(folder/'rgb.png'),output=str(folder/'original_mask.png'))))
    if len(segmentation_pending)==8:SEGMENT_QUEUE.put(segmentation_pending[:]);segmentation_pending.clear()
   if len(pending_images)>=16:pending_images.pop(0).result()
   B.FRAMES[fid]=dict(sample=s,record=rec,folder=folder);samples.append(s);frames.append(base_frame(s));selected.append(fid);B.write(folder/'automatic.json',dict(record=rec,afe=decision,fine_detection=fine_result,errors=errors))
 def save_selected(*item):
  queued_ids.add(item[0]);selected_pending.append(item)
  if len(selected_pending)==2:save_selected_batch(selected_pending);selected_pending.clear()
 def read_batches():
  batch=[]
  while True:
   value=packet(decoder)
   if value.get('eof'):break
   image=np.frombuffer(exact_read(decoder.stdout,int(np.prod(value['shape']))),np.uint8).reshape(value['shape']);batch.append((value,image))
   if len(batch)==8:yield batch;batch=[]
  if batch:yield batch
 def decoded_batches():
  from queue import Queue
  import threading
  queue=Queue(maxsize=2)
  def produce():
   try:
    for batch in read_batches():queue.put(batch)
   except Exception as error:queue.put(error)
   finally:queue.put(None)
  thread=threading.Thread(target=produce,daemon=True);thread.start()
  while True:
   batch=queue.get()
   if batch is None:break
   if isinstance(batch,Exception):raise batch
   yield batch
  thread.join()
 with (root/'afe.jsonl').open('w') as log:
  for decoded_batch in decoded_batches():
   t0=time.perf_counter();coarse_results=models.coarse([image for _,image in decoded_batch]);frontend_detail['locator']+=time.perf_counter()-t0
   for (p,image),(boxes,scores) in zip(decoded_batch,coarse_results):
    fid=p['id']
    frontend_detail['decoder_read']+=p['read_seconds'];frontend_detail['color_conversion']+=p['color_conversion_seconds'];t0=time.perf_counter()
    h,w=image.shape[:2];coarse=boxes[0] if len(boxes) else lastbox if lastbox is not None else np.array([0,0,w,h]);lastbox=coarse
    side=max(16,int(np.ceil(max(coarse[2]-coarse[0],coarse[3]-coarse[1])*1.1)));low=np.array([round((coarse[0]+coarse[2]-side)/2),round((coarse[1]+coarse[3]-side)/2)],int);canvas=np.zeros((side,side,3),np.uint8);sl=np.maximum(low,0);sh=np.minimum(low+side,[w,h])
    if np.all(sh>sl):canvas[sl[1]-low[1]:sh[1]-low[1],sl[0]-low[0]:sh[0]-low[0]]=image[sl[1]:sh[1],sl[0]:sh[0]]
    decision=afe.push(cv2.resize(canvas,(128,128),interpolation=cv2.INTER_AREA),fid);decision.update(coarse_box=np.asarray(coarse).tolist(),coarse_detected=bool(len(boxes)),roi_xywh=[*low.tolist(),side,side],timestamp_s=p['timestamp_s']);log.write(json.dumps(decision)+'\n')
    stamp=p['timestamp_s'] if p['timestamp_s'] is not None else fid/meta['fps']
    frontend_detail['afe']+=time.perf_counter()-t0
    if decision['selected']:
     t0=time.perf_counter();save_selected(fid,image,coarse,decision,stamp);frontend_detail['fine_points_and_save']+=time.perf_counter()-t0
    last=(fid,image,coarse,decision,stamp)
    if fid%20==0:progress('逐帧定位与 AFE5 抽帧',decoded=fid+1,selected=len(selected),total=int(meta['frames']))
 if last is None:raise ValueError('视频没有可解码帧')
 if last[0] not in queued_ids:
  last[3].update(selected=True,reason='final');save_selected(*last)
 if selected_pending:save_selected_batch(selected_pending);selected_pending.clear()
 if SEGMENT_QUEUE is not None:
  if segmentation_pending:SEGMENT_QUEUE.put(segmentation_pending[:])
  SEGMENT_QUEUE.put(None)
 decoder.wait();afe.close()
 for future in pending_images:future.result()
 image_writer.shutdown()
 stage_times['decode_locator_afe_fine_points']=time.perf_counter()-tick
 write_search_result(root/'samples.json',samples);B.write(root/'selection.json',dict(frame_ids=selected,total_decoded=last[0]+1,threshold=5,roi_size=128,gray='libswscale native',coarse_every_frame=True,last_frame=last[0],unselected_frames_saved=0))
 B.write(root/'frontend_times.json',stage_times)
 B.write(root/'frontend_detail.json',dict(times=frontend_detail,note='Decoder overlaps frontend; do not sum decoder time with frontend wall time.'))
 finish(meta,assets,selected,last[0]+1)
def finish(meta,assets,selected,total_decoded):
 global ONLINE
 if AUTO_SEARCH:
  search_request=root/'online_request.json';B.write(search_request,dict(root=str(root),samples=samples,fps=meta['fps'],scramble=request['scramble']))
  ONLINE=subprocess.Popen([sys.executable,'-u',str(B.P/'online_search.py'),str(search_request)],stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=(root/'online_search.log').open('w'),text=True,bufsize=1)
 overlap_started=time.perf_counter();segment_executor=ThreadPoolExecutor(max_workers=1)
 def segment_all():
  tick=time.perf_counter();items=[dict(image=str(B.FRAMES[s['id']]['folder']/'rgb.png'),output=str(B.FRAMES[s['id']]['folder']/'original_mask.png')) for s in samples]
  reqpath=root/'segmentation_request.json';resultpath=root/'segmentation_detail.json';B.write(reqpath,dict(items=items,result=str(resultpath)))
  if SEGMENT_FUTURE is not None:
   stream_seconds=SEGMENT_FUTURE.result();result=json.loads(resultpath.read_text());stage_times['segmentation_stream_wall']=stream_seconds
  elif B.DEVICE=='cuda':
   proc=child('segment_batch',B.cfg['seg_model'],reqpath)
   proc.stdin.close();output=proc.stdout.read();code=proc.wait()
   if code:raise RuntimeError('Batch segmentation failed; inspect segment_batch.log')
   result=json.loads(resultpath.read_text())
  else:
   proc=child('segment',B.cfg['seg_model']);responses=[]
   try:
    for item in items:
     proc.stdin.write((json.dumps(item)+'\n').encode());proc.stdin.flush();res=response_json(proc);responses.append(res)
     if not res['ok']:
      image=cv2.imread(item['image']);cv2.imwrite(item['output'],np.zeros(image.shape[:2],np.uint8))
   finally:proc.stdin.write(b'{"close":true}\n');proc.stdin.flush();proc.wait()
   result=dict(results=responses)

  for s,res in zip(samples,result['results']):
   if not res['ok']:s['errors'].append(res['error'])
   mask=cv2.imread(str(B.FRAMES[s['id']]['folder']/'original_mask.png'),0)
   cv2.imwrite(str(assets/f"{s['id']}_mask_binary.png"),B.crop_mask(mask,s['box']))
  return time.perf_counter()-tick
 segment_future=segment_executor.submit(segment_all)
 from calibration import estimate
 def query(rec,k):
  if FRAME_POOL is not None:return FRAME_POOL.submit(calibration_query,rec,k).result()
  B.K=k;return B.pose_request(rec)
 tick=time.perf_counter();calib=estimate([x['record'] for x in B.FRAMES.values()],samples[0]['size'],query,progress);B.K=np.asarray(calib['K']);B.write(root/'camera_estimate.json',calib);stage_times['independent_calibration']=time.perf_counter()-tick
 try:stage_times['segmentation']=segment_future.result()
 finally:segment_executor.shutdown()
 stage_times['segmentation_calibration_wall']=time.perf_counter()-overlap_started
 project=dict(project_id=root.name,name=request['name'],video=request['video'],video_sha256=request['video_sha256'],source_group=request['video_sha256'],split=request['split'],scramble=request['scramble'],K=B.K.tolist(),intrinsics_source=str(root/'camera_estimate.json'),color_model=str(B.MODEL),frame_ids=selected,selection='L192 every frame -> ROI128 native AFE5 -> D50 -> neck_mild',fps=meta['fps'],status='processing',calibration_warning=calib['stability_warning'])
 project['source_group']=request.get('source_group') or request['video_sha256'];B.write(root/'project.json',project);tick=time.perf_counter()
 workers=int(os.environ.get('GODSEYE_FRAME_WORKERS','8'));pose_sum=color_sum=total_worker_sum=review_save_seconds=0.
 # Close the calibration worker before starting the independent frame workers.
 if B.POSE and B.POSE.poll() is None:
  B.POSE.stdin.write('{"command":"close"}\n');B.POSE.stdin.flush();B.POSE.wait(timeout=30);B.POSE=None
 global FRAME_POOL
 if FRAME_POOL is None:FRAME_POOL=ProcessPoolExecutor(max_workers=workers,mp_context=multiprocessing.get_context('spawn'),initializer=initialize,initargs=(str(root),max(1,8//workers)))
 with FRAME_POOL as pool:
  for i,answer in enumerate(pool.map(process_frame,frames,chunksize=1)):
   if answer.get('fatal'):raise RuntimeError('Worker dependency failure: '+answer['error'])
   f=frames[i];progress('姿态与颜色',completed=i+1,total=len(frames))
   if 'result' in answer:
    result=answer['result'];compact=dict(result,candidates=[]);f.update(actualResult=compact,liveCandidates=[],selectedCandidate=0,colors=result['colors']);samples[i]['polygons']=result['polygons'];samples[i]['original_colors']=result['colors'];pose_sum+=result['pose_seconds'];color_sum+=result['color_seconds'];total_worker_sum+=result['total_seconds']
   else:f.update(error=answer['error'],dirty=True);samples[i]['errors'].append(answer['error'])
   if ONLINE:
    ONLINE.stdin.write(json.dumps(dict(frame_id=f['id'],job=f.get('actualResult',{}).get('job'),point_count=len(f['points'])))+'\n');ONLINE.stdin.flush()
   if (i+1)%8==0 or i+1==len(frames):
    save_tick=time.perf_counter()
    write_search_result(root/'review.json',dict(project_id=root.name,project=request['name'],source_group=request['video_sha256'],split=request['split'],source_video=request['video'],scramble=request['scramble'],current=0,frames=frames,demo_only=False,training_eligible=False,pipeline_actual=True,dataset_scope='AFE selected frames'))
    review_save_seconds+=time.perf_counter()-save_tick
  pool_work_finished=time.perf_counter()
 B.write(root/'pose_color_detail.json',dict(workers=workers,pose_worker_seconds_sum=pose_sum,color_worker_seconds_sum=color_sum,total_worker_seconds_sum=total_worker_sum,review_save_seconds=review_save_seconds,pool_shutdown_seconds=time.perf_counter()-pool_work_finished,note='Worker durations overlap; use pose_color wall time for totals.'))
 stage_times['pose_color']=time.perf_counter()-tick
 close_color_broker()
 if ONLINE:
  ONLINE.stdin.close();search_output=ONLINE.stdout.read();code=ONLINE.wait()
  if code:raise RuntimeError('Online search failed; inspect online_search.log')
  stage_times['pose_color_search_wall']=time.perf_counter()-tick
 write_search_result(root/'samples.json',samples);B.write(root/'timings.json',dict(stages={k:v for k,v in stage_times.items() if k not in (('segmentation','independent_calibration','pose_color','segmentation_stream_wall') if AUTO_SEARCH else ('segmentation','independent_calibration','segmentation_stream_wall'))},overlapping_stages={k:stage_times[k] for k in (('segmentation','independent_calibration','pose_color','segmentation_stream_wall') if AUTO_SEARCH else ('segmentation','independent_calibration','segmentation_stream_wall')) if k in stage_times},automatic_search=json.loads((root/'search_summary.json').read_text()) if AUTO_SEARCH else None,timing_note='Add stages only; segmentation/calibration and optional pose/search overlap.',total_seconds=time.perf_counter()-started,selected=len(samples),decoded=total_decoded,failures=sum(bool(f.get('error')) for f in frames),resumed='--resume' in sys.argv))
 project['status']='ready';B.write(root/'project.json',project);B.write(root/'progress.json',dict(status='done',stage='可开始人工审核',project_id=root.name,selected=len(samples),timings=json.loads((root/'timings.json').read_text())))
if __name__=="__main__":
 try:
  if '--resume' in sys.argv:
   samples=json.loads((root/'samples.json').read_text());frames=[base_frame(s) for s in samples]
   for s in samples:B.FRAMES[s['id']]=dict(sample=s,record=json.loads((root/f"frames/{s['id']}/automatic.json").read_text())['record'],folder=root/f"frames/{s['id']}")
   if (root/'frontend_times.json').exists():stage_times.update(json.loads((root/'frontend_times.json').read_text()))
   selection=json.loads((root/'selection.json').read_text());finish(json.loads((root/'video_info.json').read_text()),B.WEB/'assets'/root.name,selection['frame_ids'],selection['total_decoded'])
  else:main()
 except Exception:
  write_search_result(root/'samples.json',samples);B.write(root/'progress.json',dict(status='error',stage='处理未完成，已保留中间结果',error=traceback.format_exc()));raise
 finally:
  if SEGMENT_EXECUTOR is not None:
   if not SEGMENT_FUTURE.done():SEGMENT_QUEUE.put(None)
   SEGMENT_EXECUTOR.shutdown(wait=True)
  if ONLINE is not None and ONLINE.poll() is None:ONLINE.terminate();ONLINE.wait(timeout=30)
  if FRAME_POOL is not None:FRAME_POOL.shutdown(wait=True,cancel_futures=True)
  close_color_broker()
  if B.POSE and B.POSE.poll() is None:B.POSE.stdin.write('{"command":"close"}\n');B.POSE.stdin.flush();B.POSE.wait(timeout=30)
