from pathlib import Path
import sys,json,hashlib
import cv2
from d50_runtime.locator_runner import OVRunner
root=Path(__file__).resolve().parent
# Place detector.xml AND detector.bin in this directory before running.
for f in json.loads((root/'WEIGHT_IDENTITY.json').read_text())['files']:
    assert hashlib.sha256((root/f['filename']).read_bytes()).hexdigest()==f['sha256']
image=cv2.imread(sys.argv[1]);assert image is not None
runner=OVRunner(root/'detector.xml',size=320,rect=True,threads=4,precision='F')
runner.prepare([image])
print(json.dumps(runner.predict(image),ensure_ascii=False,indent=2))
