"""单照片端到端推理：仅加载学生权重，不加载A/B/C/D模型。"""
import argparse
import json
from pathlib import Path
import time
import cv2
import numpy as np
import torch
from .data import letterbox,draw_net
from .architectures import MODELS

def infer(a):
    torch.set_num_threads(4)
    ck=torch.load(a.checkpoint,map_location='cpu',weights_only=False)
    if ck.get('input_variant')=='crop192' and not a.prepared_crop:
        raise ValueError('该模型需要分割bbox加15%留白的裁剪输入；准备对应裁剪后传--prepared-crop，不能将其当纯整图模型')
    model=MODELS[ck.get('arch','cnn')]().eval();model.load_state_dict(ck['state_dict'])
    source=cv2.imread(str(a.image))
    if source is None:raise ValueError('无法读取输入照片')
    def forward():
        small=letterbox(source,ck['input_size'])
        x=torch.from_numpy(cv2.cvtColor(small,cv2.COLOR_BGR2RGB).transpose(2,0,1).copy()).float()[None]/255
        return model(x)
    with torch.inference_mode():
        for _ in range(3):forward()
        times=[]
        for _ in range(20):
            start=time.perf_counter();color,acceptance=forward();times.append(1000*(time.perf_counter()-start))
    probability=color.softmax(-1)[0].numpy();acceptance=acceptance.sigmoid()[0].numpy()
    labels=probability.argmax(-1);labels[acceptance<ck['acceptance_threshold']]=7
    a.output.parent.mkdir(parents=True,exist_ok=True)
    cv2.imwrite(str(a.output.with_suffix('.png')),draw_net(labels,48))
    a.output.with_suffix('.json').write_text(json.dumps(dict(face_order='URFDLB',colors=labels.tolist(),
        color_probabilities=probability.tolist(),teacher_acceptance_probability=acceptance.tolist(),
        threshold=ck['acceptance_threshold'],median_ms=float(np.median(times)),
        timing_scope='CPU, input letterbox + tensor conversion + network; excluding file decode and checkpoint load'),indent=2))
    print(a.output.with_suffix('.png'),float(np.median(times)))

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint',type=Path,required=True);p.add_argument('--image',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--prepared-crop',action='store_true',help='显式确认输入为crop192训练约定的定位裁剪')
    infer(p.parse_args())
