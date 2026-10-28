import os,json,time
os.environ['GODSEYE_DEVICE']='cpu'
import backend as B
import numpy as np,cv2,openvino as ov,torch
from gpu_runtime import Request
from d50_runtime.locator_runner import preprocess
report=[]
for kind,xml in [('locator',B.cfg['locator']),('keypoints',B.cfg['keypoints']),('fine',str(B.T/'detector.xml'))]:
 core=ov.Core();model=core.read_model(xml)
 if kind=='fine':model.reshape({model.input(0):[1,3,320,320]})
 cpu=core.compile_model(model,'CPU',{'INFERENCE_PRECISION_HINT':'f32','INFERENCE_NUM_THREADS':4})
 gpu=Request(xml);cases=[]
 for fid in [0,211,547]:
  image=cv2.imread(str(B.P/f'projects/13p24_review/frames/{fid}/rgb.png'))
  rec=json.loads((B.P/f'projects/13p24_review/frames/{fid}/automatic.json').read_text())['record'];roi=rec['roi_xyxy']
  crop=B.F.crop_resize(image,roi[:2],roi[2:],320)
  x=B.F.letterbox(image,192)[0] if kind=='locator' else preprocess(crop,320,True)[0] if kind=='fine' else np.ascontiguousarray(crop[:,:,::-1].transpose(2,0,1)[None],np.float32)/255
  a=list(cpu([x]).values());gpu.infer({0:x});b=gpu.outputs
  assert [v.shape for v in a]==[v.shape for v in b],(kind,[v.shape for v in a],[v.shape for v in b])
  errors=[float(np.max(np.abs(v-w))) for v,w in zip(a,b)]
  if kind=='locator':
   ab=B.F.decode_l192_locator(a,192,.45,.5);bb=B.F.decode_l192_locator(b,192,.45,.5)
   semantic={'same_count':len(ab[0])==len(bb[0]),'max_box_difference':float(np.max(np.abs(ab[0]-bb[0])))}
  elif kind=='keypoints':
   def decode(outputs):
    h,o=[v[0] for v in outputs]
    if h.shape[0]!=2:h,o=o,h
    return B.F.decode_point(h,o)
   ab,bb=decode(a),decode(b);semantic={'same_count':len(ab)==len(bb),'same_kinds':[p['kind'] for p in ab]==[p['kind'] for p in bb]}
  else:semantic={}
  cases.append(dict(frame=fid,max_absolute_errors=errors,decoded=semantic))
 report.append(dict(model=kind,outputs=[v.name for v in gpu.model_outputs],cases=cases))
B.write(B.P/'runtime/model_parity.json',report);print(json.dumps(report,indent=2))
