"""Retained-frame input adapter; frozen 0.9 search code is unchanged."""
import os,sys,json,runpy
from pathlib import Path
request=Path(sys.argv[1]);data=json.loads(request.read_text(encoding='utf-8'))
frames=data['review']['frames'];retained=[f for f in frames if not f.get('discarded')]
if not retained:raise ValueError('没有保留帧可参与最终检验')
data['review']['frames']=retained
data['discarded_frame_ids']=[f['id'] for f in frames if f.get('discarded')]
filtered=request.parent/'verify_retained_request.json'
filtered.write_text(json.dumps(data,ensure_ascii=False),encoding='utf-8')
sys.argv[1]=str(filtered)
tenant=Path(os.environ['GODSEYE_TENANT_ROOT'])
runpy.run_path(str(tenant.parent/'studio_local/verify_project.py'),run_name='__main__')
