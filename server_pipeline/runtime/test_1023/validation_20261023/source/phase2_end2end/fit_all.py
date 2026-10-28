"""用交叉验证内部验证选择的轮数/阈值，在全部三视频上重训交付模型。"""
import argparse
import json
from pathlib import Path
import random
import time
import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader,TensorDataset
from core.pipeline.geometry_cache import digest_file,write_json
from .model import CubeNet,loss_function

def fit(a):
    torch.set_num_threads(4);random.seed(42);np.random.seed(42);torch.manual_seed(42)
    data=json.loads((a.dataset/'dataset.json').read_text());rows=data['samples']
    if not data['complete']:raise ValueError('未完成数据集')
    reports=[json.loads(p.read_text()) for p in sorted(a.runs.glob('holdout_*/report.json'))]
    if {r['heldout'] for r in reports}!={r['video'] for r in rows}:raise ValueError('缺少留一视频实验')
    digest=digest_file(a.dataset/'dataset.json')
    if any(r['dataset_sha256']!=digest for r in reports):raise ValueError('交叉验证数据版本不一致')
    epochs=int(np.median([r['selected_epoch'] for r in reports]))
    threshold=float(np.median([r['threshold'] for r in reports]))
    for row in rows:
        if digest_file(a.dataset/row['image'])!=row['image_sha256']:raise ValueError('图像摘要错误')
    a.output.mkdir(parents=True,exist_ok=False)
    x=torch.from_numpy(np.stack([cv2.cvtColor(cv2.imread(str(a.dataset/r['image'])),cv2.COLOR_BGR2RGB).transpose(2,0,1) for r in rows])).float()/255
    y=torch.tensor([r['labels'] for r in rows]);conf=torch.tensor([r['confidence'] for r in rows])
    loader=DataLoader(TensorDataset(x,y,conf),batch_size=32,shuffle=True)
    model=CubeNet();optimizer=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.01)
    scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,epochs)
    started=time.perf_counter();history=[]
    for epoch in range(1,epochs+1):
        model.train();total=0
        for image,label,confidence in loader:
            image=(image*(.85+.3*torch.rand(len(image),1,1,1))).clamp(0,1)
            optimizer.zero_grad(set_to_none=True);c,v=model(image);loss=loss_function(c,v,label,confidence)
            loss.backward();optimizer.step();total+=loss.item()*len(image)
        scheduler.step();history.append(dict(epoch=epoch,loss=total/len(rows)))
        if epoch==1 or epoch%5==0:print('all',epoch,history[-1],flush=True)
    torch.save(dict(state_dict=model.state_dict(),input_size=data['size'],face_order='URFDLB',unknown=7,
                    selected_epoch=epochs,seed=42,acceptance_threshold=threshold),a.output/'best.pt')
    write_json(a.output/'report.json',dict(samples=len(rows),videos=sorted({r['video'] for r in rows}),epochs=epochs,
        acceptance_threshold=threshold,dataset_sha256=digest,checkpoint_sha256=digest_file(a.output/'best.pt'),
        seconds=time.perf_counter()-started,history=history,
        evaluation='No independent test for this all-data model. See held-out-video experimental checkpoints; do not attach their metrics to this checkpoint.'))

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for key in ['dataset','runs','output']:p.add_argument('--'+key,type=Path,required=True)
    fit(p.parse_args())
