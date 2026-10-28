from http.server import ThreadingHTTPServer,SimpleHTTPRequestHandler
from urllib.parse import urlparse
from pathlib import Path
import json,traceback,os,uuid,hashlib,subprocess
import backend as B
import project_jobs as PJ
class Handler(SimpleHTTPRequestHandler):
 def __init__(self,*args,**kwargs):super().__init__(*args,directory=str(B.WEB),**kwargs)
 def json(self,data,status=200):
  body=json.dumps(data,ensure_ascii=False).encode();self.send_response(status);self.send_header('Content-Type','application/json; charset=utf-8');self.send_header('Cache-Control','no-store');self.send_header('Content-Length',str(len(body)));self.end_headers();self.wfile.write(body)
 def do_GET(self):
  path=urlparse(self.path).path
  if path=='/api/projects':return self.json(PJ.project_list())
  if path=='/api/project':return self.json(dict(project_id=B.ROOT.name,metadata=json.loads((B.ROOT/'project.json').read_text()),samples=[x['sample'] for x in B.FRAMES.values()]))
  if path.startswith('/api/frame/'):
   try:
    pid,fid,job=path.split('/')[-3:]
    if pid!=B.ROOT.name:return self.json({'error':'项目已切换'},409)
    file=B.ROOT/f'frames/{int(fid)}/revisions/{PJ.valid_id(job)}/response.json';return self.json(json.loads(file.read_text()))
   except Exception:return self.json({'error':'该帧尚无计算结果'},404)
  if path.startswith('/api/tasks/'):
   j=PJ.JOBS.get(path.rsplit('/',1)[-1]);return self.json(j or {'error':'任务不存在'},200 if j else 404)
  if path.startswith('/download/'):
   try:
    filename=path.rsplit('/',1)[-1];token=PJ.valid_id(filename.removesuffix('.zip'));file=PJ.EXPORTS/(token+'.zip')
    if not file.is_file():return self.json({'error':'导出文件不存在'},404)
    self.send_response(200);self.send_header('Content-Type','application/zip');self.send_header('Content-Disposition','attachment; filename="'+file.name+'"');self.send_header('Content-Length',str(file.stat().st_size));self.end_headers()
    with file.open('rb') as f:
     while True:
      part=f.read(1024*1024)
      if not part:break
      self.wfile.write(part)
    return
   except ValueError:return self.json({'error':'下载路径无效'},400)
  if path=='/api/health':return self.json(dict(service='GodsEye remote inference',version='0.9',cross_frame_batches=dict(coarse=8,fine=2,keypoints=2,segmentation=8),color_batch_mode='grouped_transfer_independent_frame_forward',automatic_search_available=True,segmentation_batch=int(os.environ.get('GODSEYE_SEG_BATCH','8')),logical_cpus=len(os.sched_getaffinity(0)),search_implementation=os.environ.get('GODSEYE_SEARCH_IMPLEMENTATION','native'),search_threads=int(os.environ.get('GODSEYE_SEARCH_THREADS','8')),frame_workers=int(os.environ.get('GODSEYE_FRAME_WORKERS','8')),token=B.TOKEN,frames=list(B.FRAMES),K=B.K.tolist(),model=str(B.MODEL),scope='remote full video review and dataset export',device=os.environ.get('GODSEYE_DEVICE','cuda')))
  if path.startswith('/api/jobs/'):
   result=B.JOBS.get(path.rsplit('/',1)[-1]);return self.json(result or {'error':'任务不存在'},200 if result else 404)
  if path=='/api/saved':
   p=B.ROOT/'review.json';return self.json(json.loads(p.read_text()) if p.exists() else None)
  return super().do_GET()
 def do_POST(self):
  try:
   if self.headers.get('X-Review-Token')!=B.TOKEN:return self.json({'error':'请刷新本地页面后重试'},403)
   size=int(self.headers.get('Content-Length','0'))
   if urlparse(self.path).path=='/api/upload':
    if not 0<size<=8*1024**3:raise ValueError('视频大小须在8GB以内')
    from urllib.parse import unquote
    name=Path(unquote(self.headers.get('X-File-Name','video.mp4'))).name
    suffix=Path(name).suffix.lower()
    if suffix not in ('.mp4','.mov','.mkv','.avi','.webm'):raise ValueError('不支持的视频格式')
    uid=uuid.uuid4().hex;path=PJ.UPLOADS/(uid+suffix);digest=hashlib.sha256();remaining=size
    with path.open('wb') as f:
     while remaining:
      part=self.rfile.read(min(1024*1024,remaining))
      if not part:raise ValueError('视频上传中断')
      f.write(part);digest.update(part);remaining-=len(part)
    B.write(PJ.UPLOADS/(uid+'.json'),dict(path=str(path),name=name,sha256=digest.hexdigest()));return self.json(dict(upload_id=uid,bytes=size))
   if not 0<size<=10*1024*1024:return self.json({'error':'请求大小无效'},400)
   payload=json.loads(self.rfile.read(size));path=urlparse(self.path).path
   if path in ('/api/import','/api/export','/api/verify'):return self.json(dict(job=PJ.launch(path.rsplit('/',1)[-1],payload)))
   if path=='/api/open':
    progress=B.P/'projects'/PJ.valid_id(payload['project_id'])/'progress.json'
    if progress.exists() and json.loads(progress.read_text()).get('status')!='done':raise ValueError('项目仍在处理或未完成，暂不能覆盖审核记录')
    meta,samples=B.load_project(B.P/'projects'/PJ.valid_id(payload['project_id']));B.write(B.P/'runtime/active_project.json',dict(project_id=B.ROOT.name));return self.json(dict(metadata=meta,samples=samples,project_id=B.ROOT.name))
   if path=='/api/open-exports':
    return self.json(dict(opened=False,path=str(PJ.EXPORTS),message='请使用本地连接器下载到D盘'))
   if path in ('/api/save','/api/recompute','/api/select') and payload.get('project_id')!=B.ROOT.name:return self.json({'error':'当前项目已切换，请刷新此页面，避免跨项目覆盖'},409)
   if path=='/api/recompute':return self.json({'job':B.start_job(payload)})
   if path=='/api/select':return self.json({'job':B.start_job(payload,B.select_candidate)})
   if path=='/api/save':
    if {int(f['id']) for f in payload['frames']}!=set(B.FRAMES):raise ValueError('保存帧集合与项目不一致')
    B.write(B.ROOT/'review.json',payload);return self.json({'saved':True,'path':str(B.ROOT/'review.json')})
   return self.json({'error':'未知操作'},404)
  except Exception:return self.json({'error':traceback.format_exc()},400)
active=B.P/'runtime/active_project.json'
if active.exists():B.load_project(B.P/'projects'/json.loads(active.read_text())['project_id'])
elif (B.ROOT/'project.json').exists():B.load_project(B.ROOT)
else:B.ROOT.mkdir(parents=True,exist_ok=True);B.write(B.ROOT/'project.json',dict(project_id=B.ROOT.name,name='新建视频项目',frame_ids=[],K=B.K.tolist()));B.write(B.ROOT/'samples.json',[])
server=ThreadingHTTPServer(('127.0.0.1',8765),Handler)
print('READY http://127.0.0.1:8765',flush=True)
try:server.serve_forever()
finally:
 if B.POSE and B.POSE.poll() is None:B.POSE.stdin.write('{"command":"close"}\n');B.POSE.stdin.flush()
