"""Same FP32 batch-eight segmentation, overlapped with frame extraction."""
import os,sys,json,time,contextlib
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import cv2,numpy as np,torch
from ultralytics import YOLO
from mask_coordinates import unletterbox_binary

def run(model_path,result_path):
    started=time.perf_counter();cv2.setNumThreads(1);torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    with contextlib.redirect_stdout(sys.stderr):model=YOLO(model_path)
    results=[];initialized=False;timings=dict(read=0.,prepare_cache=0.,inference_and_postprocess=0.,save=0.,input_wait=0.);batch_sizes=[]
    with ThreadPoolExecutor(max_workers=8) as io,torch.inference_mode():
        while True:
            tick=time.perf_counter();line=sys.stdin.readline();timings['input_wait']+=time.perf_counter()-tick
            if not line:raise EOFError('Selected-frame producer stopped early')
            items=json.loads(line)
            if items is None:break
            tick=time.perf_counter();images=list(io.map(lambda item:cv2.imread(item['image']),items));timings['read']+=time.perf_counter()-tick
            if any(image is None for image in images):raise ValueError('Cannot read selected RGB')
            if not initialized:
                with contextlib.redirect_stdout(sys.stderr):model(images[0],imgsz=1280,conf=.25,verbose=False,device='cuda',half=False)
                initialized=True;torch.cuda.reset_peak_memory_stats()
            p=model.predictor;tick=time.perf_counter()
            values=np.ascontiguousarray(np.stack(p.pre_transform(images))[...,::-1].transpose(0,3,1,2));cache=torch.from_numpy(values).to('cuda');x=cache.float().div_(255)
            torch.cuda.synchronize();timings['prepare_cache']+=time.perf_counter()-tick;tick=time.perf_counter();p.args.conf=.25
            p.batch=([item['image'] for item in items],images,['']*len(images))
            with contextlib.redirect_stdout(sys.stderr):predictions=p.postprocess(p.inference(x),x,images)
            pending=[]
            for item,image,result in zip(items,images,predictions):
                rotated=False;view=image;error=None
                if result.masks is None:
                    rotated=True;view=cv2.rotate(image,cv2.ROTATE_90_COUNTERCLOCKWISE)
                    with contextlib.redirect_stdout(sys.stderr):result=model(view,imgsz=1280,conf=.1,verbose=False,device='cuda',half=False)[0]
                if result.masks is None:mask=np.zeros(image.shape[:2],np.uint8);error='分割模型未找到魔方，请人工补画遮罩'
                else:
                    best=int(result.boxes.conf.cpu().numpy().argmax());mask=unletterbox_binary(result.masks.data[best].cpu().numpy().astype(np.uint8),view.shape[:2])*255
                    if rotated:mask=cv2.rotate(mask,cv2.ROTATE_90_CLOCKWISE)
                results.append(dict(ok=error is None,error=error,rotated_recovery=rotated));pending.append(io.submit(cv2.imwrite,item['output'],mask))
            timings['inference_and_postprocess']+=time.perf_counter()-tick;tick=time.perf_counter()
            for future in pending:
                if not future.result():raise OSError('Cannot save mask')
            timings['save']+=time.perf_counter()-tick;batch_sizes.append(len(items));print(json.dumps(dict(ok=True,frames=len(items))),flush=True)
    Path(result_path).write_text(json.dumps(dict(results=results,frames=len(results),batch_size=8,batch_sizes=batch_sizes,stages=timings,total_seconds=time.perf_counter()-started,peak_torch_gpu_bytes=torch.cuda.max_memory_allocated()),ensure_ascii=False,indent=2))
