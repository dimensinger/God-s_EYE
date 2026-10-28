"""Internal remote worker. Read one upload request, including token, from SSH stdin."""
import json,re,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from release_api import upload
v=json.load(sys.stdin)
assert re.fullmatch(r'[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+',v['repo'])
assert isinstance(v['release'],int) and v['release']>0
assert Path(v['name']).name==v['name'] and v['name'].startswith('GodsEye-server-assets-')
root=Path(v['directory']).resolve();p=(root/v['name']).resolve();assert p.parent==root
print(json.dumps(upload(v['repo'],v['token'],v['release'],p,v['sha256'])),flush=True)
