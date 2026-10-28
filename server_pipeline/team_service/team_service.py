"""Authenticated per-user workspaces around the immutable 0.9 worker release."""
import os,json,hashlib,secrets,subprocess,threading,time,http.client,shutil,re,sys
from pathlib import Path
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
from urllib.parse import urlsplit,unquote
HERE=Path(__file__).resolve().parent;ROOT=HERE.parent;RUNTIME=ROOT/'runtime';FROZEN=RUNTIME/'studio_local'
STATE=HERE/'state';STATE.mkdir(mode=0o700,exist_ok=True);REGISTRY=STATE/'accounts.json';MUTEX=threading.RLock();PROCESSES={}

def verify_frozen():
    manifest=json.loads((HERE/'frozen_manifest.json').read_text());checked=[]
    for item in manifest:
        p=FROZEN/item['path'];digest=hashlib.file_digest(p.open('rb'),'sha256').hexdigest()
        if digest!=item['sha256']:raise RuntimeError('冻结 0.9 文件发生变化：'+item['path'])
        checked.append(dict(path=item['path'],sha256=digest))
    write(STATE/'frozen_integrity.json',dict(version='0.9',checked_at=time.time(),files=checked))
def write(path,value):
    temp=path.with_suffix('.tmp');temp.write_text(json.dumps(value,ensure_ascii=False,indent=2));os.chmod(temp,0o600);os.replace(temp,path)
def accounts():return json.loads(REGISTRY.read_text()) if REGISTRY.exists() else {}
def create_account(name,admin=False,qa=False):
    if not isinstance(name,str) or not name.strip() or len(name)>80:raise ValueError('请输入1至80字的姓名或标识')
    with MUTEX:
        users=accounts();uid=secrets.token_hex(12);token=secrets.token_urlsafe(40);folder=STATE/uid;folder.mkdir(mode=0o700)
        key=folder/'transport';subprocess.run(['ssh-keygen','-q','-t','ed25519','-N','','-C','godseye-team-'+uid,'-f',str(key)],check=True)
        public=key.with_suffix('.pub').read_text().strip();ssh=Path.home()/'.ssh';ssh.mkdir(mode=0o700,exist_ok=True)
        options='restrict,port-forwarding,permitopen="127.0.0.1:8790",permitlisten="127.0.0.1:1",command="/bin/false" '
        auth=ssh/'authorized_keys'
        with auth.open('a') as f:f.write('\n'+options+public+'\n')
        os.chmod(auth,0o600)
        hostkey=Path('/etc/ssh/ssh_host_ed25519_key.pub').read_text().strip()
        invite=dict(format='GodsEye-Team-1',name=name,account_id=uid,host='114.212.173.162',port=1022,ssh_user='galaxy',remote_port=8790,host_key=hostkey,private_key=key.read_text(),access_token=token)
        users[uid]=dict(name=name,token_hash=hashlib.sha256(token.encode()).hexdigest(),admin=admin,qa=qa,enabled=True,created=time.time());write(REGISTRY,users)
        return invite
def tenant(uid):
    with MUTEX:
        process=PROCESSES.get(uid)
        if process and process.poll() is None:return int((STATE/uid/'port').read_text())
        root=RUNTIME/('studio_team_'+uid);root.mkdir(exist_ok=True)
        manifest=json.loads((HERE/'frozen_manifest.json').read_text())
        for entry in manifest:
            source=FROZEN/entry['path'];target=root/entry['path'];target.parent.mkdir(parents=True,exist_ok=True)
            if not target.exists():os.link(source,target)
        for name in ['native_expand_kernel.so']:
            target=root/name
            if not target.exists():os.link(FROZEN/name,target)
        (root/'runtime').mkdir(exist_ok=True);(root/'projects').mkdir(exist_ok=True);(root/'uploads').mkdir(exist_ok=True)
        lut=root/'runtime/hlg_exact.npy'
        if not lut.exists():os.link(FROZEN/'runtime/hlg_exact.npy',lut)
        import socket
        with socket.socket() as s:s.bind(('127.0.0.1',0));port=s.getsockname()[1]
        env=dict(os.environ,GODSEYE_TEAM_QA='1' if accounts()[uid]['qa'] else '0',GODSEYE_TENANT_ROOT=str(root),GODSEYE_TENANT_PORT=str(port),GODSEYE_STUDIO_PROJECT=str(root/'projects/empty'),GODSEYE_DEVICE='cuda',GODSEYE_SEARCH_DEVICE='cpu')
        log=(STATE/uid/'service.log').open('a');p=subprocess.Popen([str(ROOT/'.venv/bin/python'),'-u',str(HERE/'tenant_entry.py')],env=env,cwd=root,stdout=log,stderr=subprocess.STDOUT);PROCESSES[uid]=p;(STATE/uid/'port').write_text(str(port))
        for _ in range(300):
            if p.poll() is not None:raise RuntimeError('用户服务启动失败，请联系管理员')
            try:
                c=http.client.HTTPConnection('127.0.0.1',port,timeout=1);c.request('GET','/api/health');r=c.getresponse();r.read();c.close()
                if r.status==200:return port
            except OSError:time.sleep(.1)
        raise TimeoutError('用户服务启动超时')

class Handler(BaseHTTPRequestHandler):
    def log_message(self,*args):pass
    def result(self,value,status=200):
        data=json.dumps(value,ensure_ascii=False).encode();self.send_response(status);self.send_header('Content-Type','application/json; charset=utf-8');self.send_header('Content-Length',str(len(data)));self.end_headers();self.wfile.write(data)
    def dispatch(self):
        token=self.headers.get('Authorization','').removeprefix('Bearer ');users=accounts();digest=hashlib.sha256(token.encode()).hexdigest();uid=next((u for u,v in users.items() if v['enabled'] and secrets.compare_digest(v['token_hash'],digest)),None)
        if uid is None:return self.result({'error':'邀请凭据无效或已被停用'},401)
        path=urlsplit(self.path).path
        if path=='/team/me':return self.result(dict(account_id=uid,name=users[uid]['name'],admin=users[uid]['admin'],pipeline_version='0.9',qa=users[uid]['qa']))
        if path.startswith('/team/admin/'):
            if not users[uid]['admin']:return self.result({'error':'需要管理员权限'},403)
            if path=='/team/admin/accounts' and self.command=='GET':return self.result([dict(id=k,**{x:v[x] for x in ['name','enabled','admin','qa']}) for k,v in users.items()])
            size=int(self.headers.get('Content-Length',0))
            if not 0<size<=4096:return self.result({'error':'请求大小无效'},400)
            data=json.loads(self.rfile.read(size))
            if path=='/team/admin/invite':return self.result(create_account(data['name'],qa=bool(data.get('qa',False))))
            if path=='/team/admin/revoke':
                if data['id']==uid:return self.result({'error':'不能停用当前管理员'},400)
                with MUTEX:
                    users=accounts();users[data['id']]['enabled']=False;write(REGISTRY,users)
                    auth=Path.home()/'.ssh/authorized_keys';tag='godseye-team-'+data['id']
                    text=auth.read_text();auth.write_text('\n'.join(line for line in text.splitlines() if not line.rstrip().endswith(tag))+'\n');os.chmod(auth,0o600)
                return self.result({'revoked':True})
            return self.result({'error':'未知操作'},404)
        if self.command not in ('GET','POST','HEAD'):return self.result({'error':'Unsupported method'},405)
        if '..' in unquote(path).split('/') or '\\' in unquote(path):return self.result({'error':'Invalid path'},403)
        try:
            port=tenant(uid);connection=http.client.HTTPConnection('127.0.0.1',port,timeout=3600)
            connection.putrequest(self.command,self.path)
            for k,v in self.headers.items():
                if k.lower() not in ('authorization','host','connection','transfer-encoding'):connection.putheader(k,v)
            connection.putheader('Connection','close');connection.endheaders();remaining=int(self.headers.get('Content-Length',0))
            if remaining>8*1024**3:raise ValueError('文件过大')
            while remaining:
                chunk=self.rfile.read(min(1024*1024,remaining))
                if not chunk:raise EOFError('上传中断')
                connection.send(chunk);remaining-=len(chunk)
            response=connection.getresponse();self.send_response(response.status)
            for k,v in response.getheaders():
                if k.lower() not in ('connection','transfer-encoding','server','date'):self.send_header(k,v)
            self.end_headers()
            while True:
                chunk=response.read(256*1024)
                if not chunk:break
                self.wfile.write(chunk)
            connection.close()
        except (BrokenPipeError,ConnectionResetError):pass
        except Exception as e:self.result({'error':str(e)},502)
    do_GET=dispatch;do_POST=dispatch;do_HEAD=dispatch

if __name__=='__main__':
    if len(sys.argv)>1 and sys.argv[1]=='init-admin':
        if accounts():raise RuntimeError('管理员已存在，请使用管理员客户端创建邀请')
        invite=create_account('管理员',admin=True);write(STATE/'administrator.invite.json',invite);print('Administrator invitation created in protected state directory.')
    else:
        verify_frozen()
        try:ThreadingHTTPServer(('127.0.0.1',8790),Handler).serve_forever()
        finally:
            for process in PROCESSES.values():
                if process.poll() is None:process.terminate()
