import os,json,copy
from pathlib import Path
os.environ['GODSEYE_DEVICE']='cpu'
import backend as B
import numpy as np,torch
from extensions.latest.context_a import LocalPredictor
import hashlib
cpu=LocalPredictor(B.MODEL,expected_sha256=hashlib.sha256(B.MODEL.read_bytes()).hexdigest());gpu=copy.deepcopy(cpu.model).cuda();report=dict(frames=0,patches=0,max_probability_difference=0.,argmax_differences=0,threshold_differences=0)
root=B.P/'projects/video_bc175b6d96c9_37a880c9';frames=json.loads((root/'review.json').read_text())['frames']
for f in frames:
 if not f.get('actualResult'):continue
 file=root/f"frames/{f['id']}/revisions/{f['actualResult']['job']}/color_inputs.npy"
 if not file.exists():continue
 x=np.load(file);a=cpu.predict(x)
 with torch.inference_mode():b=gpu(torch.from_numpy(x).cuda()).softmax(1).cpu().numpy()
 report['frames']+=1;report['patches']+=len(x);report['max_probability_difference']=max(report['max_probability_difference'],float(np.max(np.abs(a-b))));report['argmax_differences']+=int(np.count_nonzero(a.argmax(1)!=b.argmax(1)))
 def labels(p):
  v=p.argmax(1);v[(p.max(1)<.7)|(v==6)]=7;return v
 report['threshold_differences']+=int(np.count_nonzero(labels(a)!=labels(b)))
B.write(B.P/'runtime/color_parity.json',report);print(json.dumps(report))
