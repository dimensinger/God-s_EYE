"""Training-only conditional geometry and preregistered numerical checks."""
import os
for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):os.environ[key]='1'
import json
import cv2
import numpy as np
import torch
from tools.pose_speedup_v031.phase04_data import sources
from tools.pose_speedup_v031.phase04_c1_train import tensors
from tools.pose_speedup_v031.phase01 import common_axis_state
from tools.pose_mixed_joint.geometry_adapter import geometry
from .common import RUN,OLD,write,read,verify_parent
from .geometry_loss import dynamic_points,geometry_table
from .b0_learning import network

OUT=RUN/'B2'

def metadata():
    path=OUT/'train_geometry.npz'
    if path.exists():return np.load(path)
    arrays={key:[] for key in ('R','t','K','origin','size')}
    for root in sources():
        with (root/'observations.jsonl').open(encoding='utf-8') as obs,(root/'hidden_gt.jsonl').open(encoding='utf-8') as truths:
            for observation,truth in zip(obs,truths):
                r=json.loads(observation);gt=json.loads(truth);assert r['frame_key']==gt['frame_key']
                q,_=common_axis_state(gt['scene']);box=np.asarray(r['observed_rois'][0]['roi'],float)
                for key,value in dict(R=cv2.Rodrigues(q[:3])[0],t=q[3:6],K=np.asarray(r['K']),origin=box[:2],size=np.maximum(box[2:]-box[:2],1.)).items():arrays[key].append(value)
    assert len(arrays['R'])==16384
    OUT.mkdir(parents=True,exist_ok=True);np.savez_compressed(path,**{k:np.asarray(v) for k,v in arrays.items()})
    return np.load(path)

def main():
    verify_parent();torch.set_num_threads(1);cv2.setNumThreads(1)
    if read(RUN/'B0/REVIEW.json')['result']!='PASS':raise RuntimeError('B0 review required')
    arrays=metadata();full=tensors(OLD/'phase04/C1/train.npz')
    batch=tuple(t[:4].double() if t.is_floating_point() else t[:4] for t in full)
    meta={k:torch.from_numpy(arrays[k][:4]).double() for k in arrays.files}
    true_losses=[]
    for s in range(8):
        angle=batch[3][:,s];raw=torch.stack((torch.sin(4*angle),torch.cos(4*angle)),-1)[:,None].expand(-1,4,-1,-1)
        table,info=geometry_table(raw,batch,meta)
        true_losses.append(float(table[:,0,s].max()))
    assert max(true_losses)<1e-7,true_losses
    net=network().double();p,raw=net(batch[0],batch[2]);loss,_=geometry_table(raw,batch,meta)
    fixed=loss[:,0,0].mean()
    gradient=torch.autograd.grad(fixed,raw,retain_graph=True)[0]
    head_gradient=torch.autograd.grad(fixed,tuple(net.angle.parameters()),retain_graph=True)
    checks=[]
    for layer in (0,1):
        for component in (0,1):
            direction=torch.zeros_like(raw);direction[0,0,layer,component]=1
            eps=1e-6
            plus=geometry_table(raw.detach()+eps*direction,batch,meta)[0][:,0,0].mean()
            minus=geometry_table(raw.detach()-eps*direction,batch,meta)[0][:,0,0].mean()
            numeric=float((plus-minus)/(2*eps));analytic=float(gradient[0,0,layer,component])
            checks.append(dict(layer=layer,component=component,numeric=numeric,analytic=analytic,error=abs(numeric-analytic)))
    assert max(c['error'] for c in checks)<1e-5,checks
    boundary=[]
    for degrees in (-45.001,-45.,-44.999,0.,44.999,45.,45.001):
        angles=np.radians([degrees,-degrees]);raw_test=torch.tensor(np.stack((np.sin(4*angles),np.cos(4*angles)),-1)[None,None],dtype=torch.float64)
        xyz,_=dynamic_points(raw_test);decoded=np.arctan2(raw_test.numpy()[0,0,:,0],raw_test.numpy()[0,0,:,1])/4
        expected=np.vstack((geometry().get_dynamic_corners('z',*np.degrees(decoded)),geometry().CENTERS_3D))
        error=float(np.max(np.abs(xyz.numpy()[0,0]-expected)));assert error<1e-10
        boundary.append(dict(input_degrees=degrees,decoded_degrees=np.degrees(decoded).tolist(),max_xyz_error=error,
                             note='slot wrap is discrete; derivatives are not compared across a wrap'))
    short=torch.zeros_like(raw,requires_grad=True);value,info=geometry_table(short,batch,meta)
    small_grad=torch.autograd.grad(value.sum(),short)[0]
    assert torch.isfinite(value).all() and torch.isfinite(small_grad).all() and not small_grad.any()
    invalid_t=meta['t'].clone();invalid_t[:,2]=-10
    invalid,info=geometry_table(raw,batch,meta,t_condition=invalid_t)
    assert not info['valid_conditions'].any() and not invalid.any()
    write(OUT/'geometry_checks.json',dict(result='PASS',true_angle_loss_max=max(true_losses),symmetries_checked=8,
        finite_differences=checks,angle_head_gradient_norm=float(sum(v.square().sum() for v in head_gradient).sqrt()),
        boundaries=boundary,small_vector_threshold=1e-4,small_vector_fallback='zero angle with zero angle gradient',
        invalid_depth='geometric condition excluded, original loss retained',training_rows=16384,
        perturbation_registered_before_training=dict(rotation_std_deg=2.,translation_std_fraction_of_depth=.005),
        holdout192_read=False))
    print('GEOMETRY_CHECKS_PASS',max(c['error'] for c in checks),flush=True)

if __name__=='__main__':main()
