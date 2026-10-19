"""重读同一批源帧制作输入消融：整图384、分割定位裁剪192；监督标签不变。"""
import argparse
import json
from pathlib import Path
import time
import cv2
import numpy as np
from core.pipeline.geometry_cache import digest_file,write_json
from core.shared.video_reader import VideoReader
from .data import letterbox

ROOT=Path(__file__).resolve().parents[1]

def prepare(a):
    import torch
    from ultralytics import YOLO
    torch.set_num_threads(4);cv2.setNumThreads(2)
    source=json.loads((a.dataset/'dataset.json').read_text())
    if not source['complete']:raise ValueError('未完成数据集')
    a.output.mkdir(parents=True,exist_ok=False)
    for name in ['full384','crop192']: (a.output/name).mkdir()
    weight=ROOT/'models/segmentation/seg_best_edition3.pt'
    model=YOLO(str(weight));records={}
    result=dict(dataset_sha256=digest_file(a.dataset/'dataset.json'),segmentation_sha256=digest_file(weight),
                segmentation_imgsz=a.seg_imgsz,
                crop_semantics='Segmentation bbox + 15 percent margin. Detector-assisted diagnostic, NOT pure end-to-end.',
                complete=False,records=records)
    for video in source['sources']:
        path=Path(video['video']);rows={r['frame_id']:r for r in source['samples'] if r['video']==path.stem}
        assert digest_file(path)==video['sha256']
        reader=VideoReader(str(path));started=time.perf_counter()
        try:
            for fid,frame in enumerate(reader._decoder):
                if fid not in rows:continue
                row=rows[fid];image=reader._display_frame(frame)
                assert abs(reader.last_timestamp_s-row['timestamp_s'])<1e-6
                h,w=image.shape[:2];scale=min(1,1920/max(h,w))
                image=cv2.resize(image,(round(w*scale),round(h*scale)),interpolation=cv2.INTER_AREA)
                h,w=image.shape[:2]
                # 同一解码及预处理必须重现上一轮192输入，避免实验更换像素定义。
                original=cv2.imread(str(a.dataset/row['image']))
                assert np.array_equal(letterbox(image,192),original),row['id']
                prediction=model.predict(image,conf=.1,imgsz=a.seg_imgsz,device='cpu',verbose=False)[0]
                fallback=not len(prediction.boxes)
                if fallback:box=[0,0,w,h]
                else:box=prediction.boxes.xyxy[int(prediction.boxes.conf.argmax())].cpu().numpy().tolist()
                x0,y0,x1,y1=box;dx=(x1-x0)*.15;dy=(y1-y0)*.15
                roi=[max(0,int(x0-dx)),max(0,int(y0-dy)),min(w,int(x1+dx+1)),min(h,int(y1+dy+1))]
                crop=image[roi[1]:roi[3],roi[0]:roi[2]]
                record=dict(frame_id=fid,video=path.stem,bbox=box,roi=roi,fallback=fallback,
                    cube_extent_at_full192=[(x1-x0)*192/max(h,w),(y1-y0)*192/max(h,w)])
                for name,im in [('full384',letterbox(image,384)),('crop192',letterbox(crop,192))]:
                    target=a.output/name/(row['id']+'.png');assert cv2.imwrite(str(target),im)
                    record[name]=dict(path=str(target.relative_to(a.output)),sha256=digest_file(target))
                records[row['id']]=record
                if len(records)%20==0:print(path.stem,len(records),'seconds',round(time.perf_counter()-started),flush=True)
                write_json(a.output/'inputs.json',result)
        finally:reader.release()
    assert set(records)=={r['id'] for r in source['samples']}
    result['complete']=True;write_json(a.output/'inputs.json',result)
    print('complete',len(records),'fallbacks',sum(r['fallback'] for r in records.values()),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--seg-imgsz',type=int,default=1280,help='edition3当前教师默认1280；640仅作为定位降采样诊断')
    prepare(p.parse_args())
