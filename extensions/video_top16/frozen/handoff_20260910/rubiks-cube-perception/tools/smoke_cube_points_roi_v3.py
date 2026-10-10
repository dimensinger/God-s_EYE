"""Real training-crop forward/backward checks; never takes an optimizer step."""
from pathlib import Path
import os
import sys
import json
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
BASE = Path('/home/AI_code/GodsEye_v1/figures/cube_cpu_20260911')
OUT = BASE / 'launch_records/cube_points_roi_v3'
CONFIG = OUT / 'ultralytics_config'
CONFIG.mkdir(parents=True, exist_ok=True)
os.environ.update(YOLO_CONFIG_DIR=str(CONFIG), YOLO_AUTOINSTALL='false', YOLO_OFFLINE='true')
import cv2
import numpy as np
import torch
from types import SimpleNamespace
from ultralytics import YOLO
from ultralytics.utils.torch_utils import ModelEMA
from tools.cube_point_distillation import TeacherGuidedLoss, bernoulli_distillation
from tools.train_cube_cascade_stage import state_fingerprint, sha256_file

def main():
    torch.set_num_threads(4)
    config=json.loads((ROOT/'configs/cube-points-roi-v3.json').read_text())
    checkpoint=BASE/'runs/cube_points_alignment_v2/recipe_aligned/weights/best_points.pt'
    assert sha256_file(checkpoint)==config['expected_pretrained_sha256']
    student=YOLO(checkpoint).model.float()
    assert state_fingerprint(student.state_dict())==config['expected_initial_state_sha256']
    student.criterion=None
    student=student.cuda().train().requires_grad_(True)
    for name,p in student.named_parameters():
        if '.dfl.' in name:p.requires_grad_(False)
    student.args=SimpleNamespace(box=7.,cls=1.,dfl=2.)
    ema=ModelEMA(student)
    teacher=YOLO(config['teacher']['path']).model.float().cuda().eval().requires_grad_(False)
    assert sha256_file(Path(config['teacher']['path']))==config['teacher']['sha256']
    criterion=TeacherGuidedLoss(student,teacher)
    student.criterion=criterion
    data=BASE/'datasets/cube_points_roi_v3'
    rows=[json.loads(x) for x in (data/'predicted_training_rois.jsonl').read_text().splitlines()]
    rows=[r for r in rows if r['manual_points']][:8]
    images=[];targets=[]
    for i,row in enumerate(rows):
        frame=cv2.imread(str(data/row['image']));h,w=frame.shape[:2]
        gain=min(256/w,256/h);rw,rh=round(w*gain),round(h*gain)
        left,top=(256-rw)//2,(256-rh)//2
        canvas=np.full((256,256,3),114,np.uint8)
        canvas[top:top+rh,left:left+rw]=cv2.resize(frame,(rw,rh))
        images.append(canvas[:,:,::-1].transpose(2,0,1))
        for line in (data/row['label']).read_text().splitlines():
            cls,x,y,bw,bh=map(float,line.split())
            targets.append([i,cls,(x*rw+left)/256,(y*rh+top)/256,bw*rw/256,bh*rh/256])
    t=torch.tensor(targets,device='cuda')
    batch={'img':torch.tensor(np.stack(images).copy(),device='cuda').float()/255,
           'batch_idx':t[:,0],'cls':t[:,1:2],'bboxes':t[:,2:]}
    loss,_=student.loss(batch)
    assert torch.isfinite(loss).all()
    loss.sum().backward()
    assert all(p.grad is None for p in teacher.parameters())
    assert any(p.grad is not None and p.grad.abs().sum()>0 for p in student.parameters())
    audit=criterion.audit()
    assert audit['eligible_anchors']>0, 'teacher gate did not activate on real train crops'
    assert getattr(ema.ema,'criterion',None) is None
    s=torch.randn(2,10,2,device='cuda',requires_grad=True)
    target=torch.randn_like(s,requires_grad=True);mask=torch.ones(2,10,dtype=torch.bool,device='cuda')
    kd=bernoulli_distillation(s,target,mask);kd.backward()
    assert s.grad.abs().sum()>0 and target.grad is None
    assert abs(bernoulli_distillation(s,s,mask).item())<1e-6
    assert bernoulli_distillation(s,target,~mask).item()==0
    student.zero_grad(set_to_none=True)
    empty={**batch,'batch_idx':t[:0,0],'cls':t[:0,1:2],'bboxes':t[:0,2:]}
    background_loss,_=student.loss(empty)
    assert torch.isfinite(background_loss).all()
    background_loss.sum().backward()
    result={'status':'PASS','real_training_crops':len(rows),'manual_boxes':len(targets),
            'optimizer_steps':0,'loss':loss.detach().cpu().tolist(),'teacher_audit':audit,
            'background_loss':background_loss.detach().cpu().tolist(),
            'student_gradient_present':True,'teacher_gradient_absent':True,
            'EMA_teacher_absent':True,'warm_start_sha256':config['expected_pretrained_sha256']}
    (OUT/'smoke_test.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result),flush=True)

if __name__=='__main__':main()
