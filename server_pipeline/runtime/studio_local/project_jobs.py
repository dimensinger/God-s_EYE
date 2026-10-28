import json,re,uuid,subprocess,time,hashlib,threading,os
from pathlib import Path
import backend as B
JOBS={};JOB_LOCK=threading.Lock();UPLOADS=B.P/'uploads';UPLOADS.mkdir(exist_ok=True)
EXPORTS=B.G/'exports';EXPORTS.mkdir(exist_ok=True)
def valid_id(value):
 if not re.fullmatch(r'[a-zA-Z0-9_-]{1,90}',str(value)):raise ValueError('标识无效')
 return str(value)
def metadata(pid):return json.loads((B.P/'projects'/valid_id(pid)/'project.json').read_text())
def project_list():
 result=[]
 for p in (B.P/'projects').iterdir():
  if (p/'project.json').exists():
   progress=p/'progress.json'
   if progress.exists() and json.loads(progress.read_text()).get('status')!='done':continue
   m=json.loads((p/'project.json').read_text())
   if m.get('internal_benchmark'):continue
   result.append(dict(id=p.name,name=m.get('name',p.name),frames=len(m['frame_ids']),split=m.get('split','unassigned')))
 return result
def launch(kind,payload):
 if kind=='import':
  upload=json.loads((UPLOADS/(valid_id(payload['upload_id'])+'.json')).read_text());scramble=payload.get('scramble','').strip()
  if not scramble or any(not re.fullmatch(r"[URFDLB](?:2|')?",x) for x in scramble.split()):raise ValueError('请输入有效打乱公式')
  split=payload.get('split','unassigned')
  if split not in ('train','validation','test','unassigned'):raise ValueError('数据用途无效')
  pid='video_'+upload['sha256'][:12]+'_'+uuid.uuid4().hex[:8];root=B.P/'projects'/pid;root.mkdir()
  request=dict(root=str(root),video=upload['path'],video_sha256=upload['sha256'],source_group=str(payload.get('source_group','')).strip()[:160] or upload['sha256'],name=payload.get('name') or upload['name'],split=split,scramble=scramble,automatic_search=payload.get('automatic_search',False))
  if not isinstance(request['automatic_search'],bool):raise ValueError('automatic_search must be boolean')
 else:
  pid=valid_id(payload['project_id']);root=B.P/'projects'/pid;request=dict(root=str(root),export_root=str(EXPORTS),split=payload.get('split','unassigned'))
  # Immutable snapshot of saved human decisions, captured before queued work.
  request['review']=json.loads((root/'review.json').read_text());request['kind']=kind
 job=uuid.uuid4().hex;folder=B.P/'runtime/jobs'/job;folder.mkdir(parents=True);req=folder/'request.json';B.write(req,request)
 progress=root/'progress.json' if kind=='import' else folder/'progress.json'
 JOBS[job]=dict(status='running',stage='排队等待',project_id=pid,kind=kind)
 def run():
  with JOB_LOCK:
   script='import_video.py' if kind=='import' else 'export_dataset.py' if kind=='export' else 'verify_project.py'
   with (folder/'worker.log').open('w') as log:
    proc=subprocess.Popen([B.cfg['pose_python'],'-u',str(B.P/script),str(req)],stdout=log,stderr=subprocess.STDOUT)
    while proc.poll() is None:
     if progress.exists():
      try:
       state=json.loads(progress.read_text())
       if state.get('status')=='done':state.update(status='running',stage='正在完成结果写入')
       JOBS[job].update(state)
      except (OSError,ValueError):pass
     time.sleep(.5)
   if proc.returncode:JOBS[job].update(status='error',error=(folder/'worker.log').read_text()[-6000:])
   elif progress.exists():JOBS[job].update(json.loads(progress.read_text()))
   else:JOBS[job].update(status='error',error='任务未写入完成记录')
 threading.Thread(target=run,daemon=True).start();return job
