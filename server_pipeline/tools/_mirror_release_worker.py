"""Copy one verified static asset between authorized private repository releases."""
import hashlib,json,sys,urllib.request
from pathlib import Path
from urllib.parse import urlparse
sys.path.insert(0,str(Path(__file__).resolve().parent))
from release_api import upload
from fetch_assets import SafeRedirect
v=json.load(sys.stdin);root=Path(v['directory']).resolve();root.mkdir(parents=True,exist_ok=True)
name=v['name'];assert Path(name).name==name and name.startswith('GodsEye-server-assets-')
url=v['source_url'];assert urlparse(url).netloc=='api.github.com' and url.startswith('https://api.github.com/repos/IcyDawn/GodsEye_Base/releases/assets/')
p=(root/name).resolve();assert p.parent==root
if not p.exists():
    req=urllib.request.Request(url,headers={'Authorization':'Bearer '+v['source_token'],'Accept':'application/octet-stream','User-Agent':'GodsEye-asset-mirror'})
    part=p.with_suffix(p.suffix+'.part');h=hashlib.sha256()
    with urllib.request.build_opener(SafeRedirect()).open(req,timeout=600) as src,part.open('wb') as dst:
        while chunk:=src.read(4*1024**2):dst.write(chunk);h.update(chunk)
    if h.hexdigest()!=v['sha256']:raise ValueError('Source release attachment differs from the asset manifest')
    part.replace(p)
result=upload(v['repo'],v['token'],v['release'],p,v['sha256'])
if result.get('github_digest')=='sha256:'+v['sha256'] or result.get('reused'):p.unlink()
print(json.dumps(result),flush=True)
