"""Minimal streaming GitHub Release upload; credentials stay in memory."""
import hashlib,http.client,json,ssl,urllib.request
from urllib.parse import quote
from pathlib import Path

def api(repo,token,path,method='GET',body=None):
    data=json.dumps(body).encode() if body is not None else None
    req=urllib.request.Request('https://api.github.com/repos/'+repo+path,data=data,method=method,headers={'Authorization':'Bearer '+token,'Accept':'application/vnd.github+json','User-Agent':'GodsEye-release-publisher','Content-Type':'application/json'})
    with urllib.request.urlopen(req,timeout=60) as response:
        data=response.read();return json.loads(data) if data else None

def upload(repo,token,release,path,expected=None):
    path=Path(path);size=path.stat().st_size
    if expected is None:
        with path.open('rb') as f:expected=hashlib.file_digest(f,'sha256').hexdigest()
    current=api(repo,token,f'/releases/{release}/assets')
    for item in current:
        if item['name']==path.name:
            if item['state']=='uploaded' and item['size']==size and item.get('digest')=='sha256:'+expected:return dict(name=path.name,size=size,sha256=expected,reused=True)
            raise RuntimeError('Existing release asset differs or is incomplete: '+path.name)
    c=http.client.HTTPSConnection('uploads.github.com',timeout=600,context=ssl.create_default_context())
    url=f'/repos/{repo}/releases/{release}/assets?name='+quote(path.name)
    c.putrequest('POST',url);c.putheader('Authorization','Bearer '+token);c.putheader('User-Agent','GodsEye-release-publisher');c.putheader('Content-Type','application/octet-stream');c.putheader('Content-Length',str(size));c.endheaders()
    h=hashlib.sha256()
    with path.open('rb') as f:
        while chunk:=f.read(4*1024**2):h.update(chunk);c.send(chunk)
    r=c.getresponse();data=r.read();status=r.status;c.close()
    if status!=201:raise RuntimeError('Upload failed for '+path.name+': HTTP '+str(status)+' '+data[:300].decode(errors='replace'))
    item=json.loads(data)
    if h.hexdigest()!=expected or item['size']!=size or item.get('digest') not in [None,'sha256:'+expected]:raise ValueError('Uploaded asset differs: '+path.name)
    return dict(name=path.name,size=size,sha256=expected,github_digest=item.get('digest'),id=item['id'])
