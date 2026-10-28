from pathlib import Path
import json,sys
from deployment import ROOT,relocate
cfg=ROOT/'test_1023/v3_20261024_13p24/run_config.json'
data=relocate(json.loads(cfg.read_text()));data['pose_python']=sys.executable;cfg.write_text(json.dumps(data,indent=2))
for name in ('runtime','uploads','projects','web/assets'):(ROOT/'studio_local'/name).mkdir(parents=True,exist_ok=True)
for file in (ROOT/'studio_local/projects/13p24_review').glob('*.json'):
 file.write_text(json.dumps(relocate(json.loads(file.read_text())),ensure_ascii=False))
print('Relocated runtime:',ROOT)
