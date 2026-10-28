"""Compare cross-frame FP32 inference with the current single-frame execution."""
import os,sys,json,time
from pathlib import Path
os.environ['GODSEYE_DEVICE']='cuda'
import backend as B
import numpy as np,cv2,torch
from gpu_runtime import Request
from d50_runtime.locator_runner import preprocess,E
from extensions.latest.context_a import LocalPredictor
root=B.G/'studio_local/projects/video_bc175b6d96c9_36735e02'
samples=json.loads((root/'samples.json').read_text());review=json.loads((root/'review.json').read_text())['frames']
batch_size=int(sys.argv[1]);report={}
for kind,path in ([] if '--color-only' in sys.argv else [('coarse',Path(B.cfg['locator'])),('fine',B.T/'detector.xml'),('points',Path(B.cfg['keypoints']))]):
    if ('--fine-default' in sys.argv or '--fine-strict' in sys.argv) and kind!='fine':continue
    single=Request(path);batch=Request(B.P/'batch_models'/str(batch_size)/path.name)
    if '--fine-strict' in sys.argv:batch=Request(B.P/'batch_models'/str(batch_size)/'detector_strict.xml')
    if '--fine-default' in sys.argv:batch.session.set_providers([('CUDAExecutionProvider',{'use_tf32':0,'cudnn_conv_algo_search':'DEFAULT'})])
    inputs=[];reference=[];decode_equal=0;maximum=0.;single_seconds=0.;batch_seconds=0.
    def decoded(outputs):
        if kind=='coarse':return B.F.decode_l192_locator(outputs,192,.45,.50)
        if kind=='fine':return E.decode_detector(outputs[0],.45,.5)
        a,b=outputs[0][0],outputs[1][0];heat,offset=(a,b) if a.shape[0]==2 else (b,a)
        return B.F.decode_point(heat,offset)
    for s in samples:
        folder=root/f"frames/{s['id']}";image=cv2.imread(str(folder/'rgb.png'))
        if kind=='coarse':x,_=B.F.letterbox(image,192)
        elif kind=='fine':
            record=json.loads((folder/'automatic.json').read_text())['record'];lo,hi=B.F.square_roi(record['coarse_box_xyxy'])
            crop=B.F.crop_resize(image,lo,hi,int(hi[0]-lo[0]));x,_=preprocess(crop,320,True)
        else:
            roi=np.array(s['box']);crop=B.F.crop_resize(image,roi[:2],roi[2:],320);x=(np.ascontiguousarray(crop[:,:,::-1].transpose(2,0,1),np.float32)/255)[None]
        inputs.append(x);tick=time.perf_counter();reference.append([a.copy() for a in single.infer({0:x})]);single_seconds+=time.perf_counter()-tick
    for lo in range(0,len(inputs),batch_size):
        group=inputs[lo:lo+batch_size];x=np.concatenate(group+[group[-1]]*(batch_size-len(group)))
        tick=time.perf_counter();outputs=batch.infer({0:x});batch_seconds+=time.perf_counter()-tick
        for j in range(len(group)):
            current=[a[j:j+1] for a in outputs];old=reference[lo+j]
            maximum=max(maximum,max(float(np.max(np.abs(a-b))) for a,b in zip(old,current)))
            decode_equal+=B.serializable(decoded(old))==B.serializable(decoded(current))
    report[kind]=dict(frames=len(inputs),max_raw_difference=maximum,exact_decoded_outputs=decode_equal,single_seconds=single_seconds,batch_seconds=batch_seconds)
    print(kind,report[kind],flush=True)
    del single,batch,inputs,reference
import hashlib
predictor=LocalPredictor(B.MODEL,expected_sha256=hashlib.sha256(B.MODEL.read_bytes()).hexdigest());predictor.model=predictor.model.to('cuda');patches=[];single=[];single_seconds=0.
for f in review:
    if not f.get('actualResult'):continue
    path=root/f"frames/{f['id']}/revisions/{f['actualResult']['job']}/color_inputs.npy"
    if not path.exists():continue
    x=np.load(path);patches.append(x);tick=time.perf_counter();single.append(predictor.predict(x));single_seconds+=time.perf_counter()-tick
tick=time.perf_counter();out=[]
for lo in range(0,len(patches),batch_size):out.append(predictor.predict(np.concatenate(patches[lo:lo+batch_size])))
batch_seconds=time.perf_counter()-tick;a=np.concatenate(single);b=np.concatenate(out)
report['color']=dict(frames=len(patches),patches=len(a),max_probability_difference=float(np.max(np.abs(a-b))),different_labels=int(np.count_nonzero(a.argmax(1)!=b.argmax(1))),different_threshold_decisions=int(np.count_nonzero((a.max(1)>=.7)!=(b.max(1)>=.7))),single_seconds=single_seconds,batch_seconds=batch_seconds)
print('color',report['color'],flush=True);B.write(B.P/f'runtime/batch_{batch_size}.json',report)
