"""GPU-resident uint8 model inputs, FP32 batches, original mask coordinates."""
import os,json,time,contextlib,traceback
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import cv2
import torch

def run(model_path, request_path):
    from ultralytics import YOLO
    from mask_coordinates import unletterbox_binary
    import sys
    req=json.loads(Path(request_path).read_text());items=req['items'];started=time.perf_counter()
    cv2.setNumThreads(1);torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    with contextlib.redirect_stdout(sys.stderr):model=YOLO(model_path)
    results=[];batch_size=max(1,int(os.environ.get('GODSEYE_SEG_BATCH','8')))
    cache_limit=int(os.environ.get('GODSEYE_GPU_INPUT_CACHE_MB','1280'))*1024**2
    timings=dict(read=0.,prepare_cache=0.,inference_and_postprocess=0.,save=0.)
    first=cv2.imread(items[0]['image'])
    if first is None:raise ValueError('Cannot read selected frame')
    with contextlib.redirect_stdout(sys.stderr):model(first,imgsz=1280,conf=.25,verbose=False,device='cuda',half=False)
    p=model.predictor;shape=p.pre_transform([first])[0].shape
    cache_limit=min(cache_limit,max(int(np.prod(shape)),torch.cuda.mem_get_info()[0]//4))
    capacity=max(1,min(len(items),cache_limit//int(np.prod(shape)),(4*1024**3)//first.nbytes))
    if capacity<len(items) and capacity>=batch_size:capacity=capacity//batch_size*batch_size
    peak_cache=0;torch.cuda.reset_peak_memory_stats()
    with ThreadPoolExecutor(max_workers=8) as io,torch.inference_mode():
        for group in range(0,len(items),capacity):
            selected=items[group:group+capacity];tick=time.perf_counter()
            images=list(io.map(lambda item:cv2.imread(item['image']),selected))
            if any(image is None for image in images):raise ValueError('Cannot read selected frame')
            timings['read']+=time.perf_counter()-tick;tick=time.perf_counter()
            cache=torch.empty((len(images),3,*shape[:2]),device='cuda',dtype=torch.uint8)
            for lo in range(0,len(images),16):
                values=np.ascontiguousarray(np.stack(p.pre_transform(images[lo:lo+16]))[...,::-1].transpose(0,3,1,2))
                cache[lo:lo+len(values)].copy_(torch.from_numpy(values))
            torch.cuda.synchronize();timings['prepare_cache']+=time.perf_counter()-tick
            peak_cache=max(peak_cache,cache.numel());pending=[]
            for lo in range(0,len(images),batch_size):
                tick=time.perf_counter();views=images[lo:lo+batch_size];p.args.conf=.25
                x=cache[lo:lo+len(views)].float().div_(255)
                p.batch=([s['image'] for s in selected[lo:lo+len(views)]],views,['']*len(views))
                with contextlib.redirect_stdout(sys.stderr):predictions=p.postprocess(p.inference(x),x,views)
                for j,result in enumerate(predictions):
                    image=views[j];rotated=False;view=image;error=None
                    if result.masks is None:
                        rotated=True;view=cv2.rotate(image,cv2.ROTATE_90_COUNTERCLOCKWISE)
                        with contextlib.redirect_stdout(sys.stderr):result=model(view,imgsz=1280,conf=.1,verbose=False,device='cuda',half=False)[0]
                    if result.masks is None:
                        mask=np.zeros(image.shape[:2],np.uint8);error='分割模型未找到魔方，请人工补画遮罩'
                    else:
                        best=int(result.boxes.conf.cpu().numpy().argmax())
                        mask=unletterbox_binary(result.masks.data[best].cpu().numpy().astype(np.uint8),view.shape[:2])*255
                        if rotated:mask=cv2.rotate(mask,cv2.ROTATE_90_CLOCKWISE)
                    item=selected[lo+j];results.append(dict(ok=error is None,error=error,rotated_recovery=rotated))
                    pending.append(io.submit(cv2.imwrite,item['output'],mask))
                timings['inference_and_postprocess']+=time.perf_counter()-tick
            tick=time.perf_counter()
            for future in pending:
                if not future.result():raise OSError('Failed to save segmentation mask')
            timings['save']+=time.perf_counter()-tick;del cache,images
    report=dict(results=results,frames=len(items),batch_size=batch_size,cache_capacity=capacity,peak_input_cache_bytes=peak_cache,
                peak_torch_gpu_bytes=torch.cuda.max_memory_allocated(),stages=timings,total_seconds=time.perf_counter()-started)
    Path(req['result']).write_text(json.dumps(report,ensure_ascii=False,indent=2));print(json.dumps(dict(ok=True,frames=len(items))),flush=True)
