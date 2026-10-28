"""Transport/review shell. All v0.9 numerical modules are unchanged."""
import os,sys,json,hashlib,threading,fcntl,time,zipfile
from pathlib import Path
import frame_patch
P=Path(os.environ['GODSEYE_TENANT_ROOT']);sys.path.insert(0,str(P));os.chdir(P)
from color_area_policy import prepare_backend
prepare_backend(P)
import backend as B
import project_jobs as PJ
# This adds export metadata to the orchestration shell, not numerical processing.
pj_source=(P/'project_jobs.py').read_text().replace("request['kind']=kind", "request['kind']=kind;request['qa_only']=os.environ.get('GODSEYE_TEAM_QA')=='1'")
exec(compile(pj_source,str(P/'project_jobs.py'),'exec'),PJ.__dict__)
import subprocess
original_popen=subprocess.Popen
def launch_process(args,*a,**kw):
    if isinstance(args,list) and any(str(v).endswith('/export_dataset.py') for v in args):
        args=[str(Path(__file__).parent/'export_entry.py') if str(v).endswith('/export_dataset.py') else v for v in args]
    if isinstance(args,list) and any(str(v).endswith('/verify_project.py') for v in args):
        args=[str(Path(__file__).parent/'verify_entry.py') if str(v).endswith('/verify_project.py') else v for v in args]
    return original_popen(args,*a,**kw)
subprocess.Popen=launch_process

class QueueLock:
    def __init__(self):self.mutex=threading.Lock();self.local=threading.local()
    def __enter__(self):
        self.mutex.acquire();self.local.file=(P.parent/'team_compute.lock').open('a');fcntl.flock(self.local.file,fcntl.LOCK_EX)
    def __exit__(self,*args):fcntl.flock(self.local.file,fcntl.LOCK_UN);self.local.file.close();self.mutex.release()
PJ.JOB_LOCK=QueueLock();PJ.EXPORTS=P/'exports';PJ.EXPORTS.mkdir(exist_ok=True)
original_start=B.start_job
def start_job(payload,func=None):
    root=P/'projects'/PJ.valid_id(payload['project_id']);target=func or B.process
    def calculate(data,job):
        with QueueLock(),B.LOCK:
            if B.ROOT!=root:B.load_project(root)
            return target(data,job)
    return original_start(payload,calculate)
B.start_job=start_job
namespace={};source=(P/'server.py').read_text();exec(compile(source.split("active=B.P/")[0],str(P/'server.py'),'exec'),namespace)
BaseHandler=namespace['Handler']
# Keep existing open-browser tokens valid across a shell-only upgrade.
stable_token=Path(__file__).parent/'state'/P.name.replace('studio_team_','')/'review_token'
if stable_token.exists():B.TOKEN=stable_token.read_text().strip()
def revision(path):return hashlib.sha256(path.read_bytes()).hexdigest() if path.exists() else None

class Handler(BaseHandler):
    def do_GET(self):
        from urllib.parse import urlparse
        path=urlparse(self.path).path
        if path=='/api/color-policy':
            from color_area_policy import VERSION,MIN_VALID_NATIVE_PIXELS
            return self.json(dict(version=VERSION,min_valid_native_pixels=MIN_VALID_NATIVE_PIXELS,training_export_minimum=1,applied=getattr(__import__('core.module_d_state.cnn_synthesizer',fromlist=['crop_facelet']).crop_facelet,'godseye_policy',None)==VERSION))
        if path=='/api/team-exports':
            rows=[]
            for p in sorted(PJ.EXPORTS.glob('*.zip'),key=lambda p:p.stat().st_mtime,reverse=True)[:100]:
                report=p.with_suffix('')/'export_report.json'
                if not report.exists():continue
                r=json.loads(report.read_text());rows.append(dict(filename=p.name,bytes=p.stat().st_size,created=p.stat().st_mtime,project_id=r['project_id'],counts=r['counts'],qa_only=r.get('qa_only',False)))
            return self.json(rows)
        if path=='/assets/data.js':
            data=('window.SAMPLES='+json.dumps([v['sample'] for v in B.FRAMES.values()])+';').encode();self.send_response(200);self.send_header('Content-Type','application/javascript');self.send_header('Content-Length',str(len(data)));self.end_headers();self.wfile.write(data);return
        if path.startswith('/api/tasks/') and path.rsplit('/',1)[-1] not in PJ.JOBS:
            job=PJ.valid_id(path.rsplit('/',1)[-1]);req=P/'runtime/jobs'/job/'request.json'
            if req.exists():
                task=json.loads(req.read_text());progress=Path(task['root'])/'progress.json' if not task.get('kind') else req.parent/'progress.json'
                value=json.loads(progress.read_text()) if progress.exists() else {}
                if value.get('status')!='done':value.update(status='error',error='服务已重启，任务中断。中间数据与本机草稿保留，请重新提交任务。')
                return self.json(value)
        if path=='/api/saved':
            with B.LOCK:
                p=B.ROOT/'review.json';data=json.loads(p.read_text()) if p.exists() else None
                if data is not None:
                    data['_server_revision']=revision(p);data['_frame_versions']=frame_patch.versions(data)
                return self.json(data)
        if path=='/api/local-snapshot':
            with B.LOCK:
                if not (B.ROOT/'review.json').exists():return self.json({'error':'请先保存项目'},400)
                destination=P/'exports'/(B.ROOT.name+'_local_backup_'+str(time.time_ns())+'.zip')
                with zipfile.ZipFile(destination,'w',zipfile.ZIP_DEFLATED,compresslevel=1) as z:
                    for p in B.ROOT.rglob('*'):
                        if p.is_file():z.write(p,'project/'+str(p.relative_to(B.ROOT)))
                    assets=B.WEB/'assets'/B.ROOT.name
                    if assets.exists():
                        for p in assets.rglob('*'):
                            if p.is_file():z.write(p,'web/assets/'+B.ROOT.name+'/'+str(p.relative_to(assets)))
                return self.json(dict(filename=destination.name,project_id=B.ROOT.name))
        if not path.startswith(('/api/','/download/')):
            from urllib.parse import unquote
            candidate=(B.WEB/unquote(path).lstrip('/')).resolve()
            if B.WEB.resolve()!=candidate and B.WEB.resolve() not in candidate.parents:return self.json({'error':'Invalid asset path'},403)
            if candidate.is_symlink():return self.json({'error':'Invalid asset path'},403)
        return super().do_GET()
    def do_POST(self):
        if self.path=='/api/save-patch':
            if self.headers.get('X-Review-Token')!=B.TOKEN:return self.json({'error':'Please reconnect'},403)
            size=int(self.headers.get('Content-Length',0))
            if not 0<size<=10*1024*1024:return self.json({'error':'Invalid request size'},400)
            payload=json.loads(self.rfile.read(size))
            try:
                root=P/'projects'/PJ.valid_id(payload.get('project_id'))
                with B.LOCK:return self.json(frame_patch.apply(root/'review.json',payload))
            except frame_patch.Conflict as e:return self.json({'error':str(e),'conflict':True,'frames':e.frames},409)
            except (ValueError,FileNotFoundError) as e:return self.json({'error':str(e)},400)
        if self.path=='/api/save':
            if self.headers.get('X-Review-Token')!=B.TOKEN:return self.json({'error':'请重新连接'},403)
            size=int(self.headers.get('Content-Length',0))
            if not 0<size<=10*1024*1024:return self.json({'error':'请求大小无效'},400)
            data=json.loads(self.rfile.read(size))
            with B.LOCK:
                if data.get('project_id')!=B.ROOT.name:return self.json({'error':'项目已切换，请重新打开'},409)
                p=B.ROOT/'review.json'
                if data.pop('_server_revision',None)!=revision(p):return self.json({'error':'另一窗口已保存新版本。当前草稿保存在本机，请重新打开项目后合并修改。','conflict':True},409)
                if {int(f['id']) for f in data['frames']}!=set(B.FRAMES):return self.json({'error':'帧集合不一致'},400)
                data.pop('_frame_versions',None);data.pop('_dirty_frame_ids',None)
                B.write(p,data);return self.json(dict(saved=True,revision=revision(p),frame_versions=frame_patch.versions(data),path=str(p)))
        with B.LOCK:return super().do_POST()

active=P/'runtime/active_project.json'
if active.exists():B.load_project(P/'projects'/json.loads(active.read_text())['project_id'])
else:
    B.ROOT=P/'projects/empty';B.ROOT.mkdir(parents=True,exist_ok=True)
    B.write(B.ROOT/'project.json',dict(project_id='empty',name='请导入视频',frame_ids=[],K=B.K.tolist()));B.write(B.ROOT/'samples.json',[])
from http.server import ThreadingHTTPServer
ThreadingHTTPServer(('127.0.0.1',int(os.environ['GODSEYE_TENANT_PORT'])),Handler).serve_forever()
