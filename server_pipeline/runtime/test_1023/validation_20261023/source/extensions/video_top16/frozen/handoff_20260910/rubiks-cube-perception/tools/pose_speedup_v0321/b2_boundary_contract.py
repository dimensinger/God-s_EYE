"""Check complete periodic slot conversion, separate from smooth derivatives."""
import cv2
import numpy as np
import torch
from torch.nn import functional as F
from scipy.optimize import linear_sum_assignment
from tools.pose_mixed_joint.geometry_adapter import axial_symmetries,geometry
from .geometry_loss import geometry_table
from .common import RUN,write

def xyz(angles):return np.vstack((geometry().get_dynamic_corners('z',*angles),geometry().CENTERS_3D))

def main():
    torch.set_num_threads(1)
    R=cv2.Rodrigues(np.array([.3,-.2,.1]))[0];t=np.array([.1,-.1,6.]);K=np.array([[640.,0,320],[0,630,240],[0,0,1]])
    size=np.array([640.,480.]);identity=next(i for i,S in enumerate(axial_symmetries()) if np.array_equal(S,np.eye(3)))
    project=lambda X:cv2.projectPoints(X,cv2.Rodrigues(R)[0],t,K,None)[0].reshape(-1,2)
    meta={k:torch.tensor(v[None],dtype=torch.float64) for k,v in dict(R=R,t=t,K=K,size=size,origin=np.zeros(2)).items()}
    checks=[]
    for first,second in ((44.999,12.),(45.001,12.),(-44.999,12.),(-45.001,12.),(12.,45.001),(12.,-45.001),(45.001,-45.001),(135.001,12.)):
        unwrapped=np.array([first,second]);canonical=(unwrapped+45)%90-45
        original=xyz(unwrapped);converted=xyz(canonical)
        distances=np.linalg.norm(original[:,None]-converted[None,:],axis=-1)
        rr,cc=linear_sum_assignment(distances);mapping=np.empty(14,int);mapping[rr]=cc
        assert np.max(distances[rr,cc])<1e-10
        clean=project(original);uv=np.empty_like(clean);uv[mapping]=clean/size
        Y=torch.full((1,8,16),-100,dtype=torch.long);Y[:,:,:14]=torch.tensor(mapping)[None,None]
        M=torch.zeros((1,16),dtype=torch.bool);M[:,:14]=True;X=torch.zeros((1,16,11),dtype=torch.float64)
        UV=torch.tensor(uv[None,None],dtype=torch.float64).expand(1,8,14,2)
        A=torch.tensor(np.radians(canonical)[None,None],dtype=torch.float64).expand(1,8,2)
        perturb=np.where(canonical>0,-.1,.1)
        decoded=canonical+perturb;raw=torch.tensor(np.stack((np.sin(4*np.radians(decoded)),np.cos(4*np.radians(decoded))),-1)[None,None],dtype=torch.float64).expand(1,4,2,2)
        actual=float(geometry_table(raw,(X,Y,M,A,UV),meta)[0][0,0,identity])
        distance=np.linalg.norm(project(xyz(unwrapped+perturb))-clean,axis=-1)/3
        expected=float(np.where(distance<=1,.5*distance**2,distance-.5).mean())
        assert abs(actual-expected)<1e-9,(unwrapped,actual,expected)
        rng=np.random.default_rng(2026092612)
        logits=torch.tensor(rng.normal(size=(14,15)),dtype=torch.float64)
        perm=np.r_[mapping,14];mapped_logits=torch.empty_like(logits);mapped_logits[:,perm]=logits
        old_ce=F.cross_entropy(logits,torch.arange(14));new_ce=F.cross_entropy(mapped_logits,torch.tensor(mapping,dtype=torch.long))
        old_expected=F.softmax(logits,-1)[:,:14]@torch.tensor(clean/size,dtype=torch.float64)
        new_expected=F.softmax(mapped_logits,-1)[:,:14]@torch.tensor(uv,dtype=torch.float64)
        assert abs(float(old_ce-new_ce))<1e-12
        assert torch.allclose(old_expected,new_expected,atol=1e-12,rtol=0)
        raw_gradient=raw.clone().requires_grad_(True)
        value=geometry_table(raw_gradient,(X,Y,M,A,UV),meta)[0][0,0,identity]
        derivative=torch.autograd.grad(value,raw_gradient)[0]
        derivative_errors=[]
        for layer in (0,1):
            direction=torch.zeros_like(raw);direction[0,0,layer,0]=1.;eps=1e-8
            plus=geometry_table(raw+eps*direction,(X,Y,M,A,UV),meta)[0][0,0,identity]
            minus=geometry_table(raw-eps*direction,(X,Y,M,A,UV),meta)[0][0,0,identity]
            difference=abs(float((plus-minus)/(2*eps)-derivative[0,0,layer,0]))
            assert difference<1e-6;derivative_errors.append(difference)
        unchanged_Y=Y.clone();unchanged_Y[:,:,:14]=torch.arange(14)
        unchanged_UV=torch.tensor((clean/size)[None,None],dtype=torch.float64).expand(1,8,14,2)
        mismatched=float(geometry_table(raw,(X,unchanged_Y,M,A,unchanged_UV),meta)[0][0,0,identity])
        checks.append(dict(unwrapped_angles=unwrapped.tolist(),canonical_angles=canonical.tolist(),
            old_to_new_slots=mapping.tolist(),slot_permutation_required=bool(not np.array_equal(mapping,np.arange(14))),
            continuous_physical_projection_loss=expected,converted_slot_loss=actual,error=abs(actual-expected),
            correspondence_ce_difference=float(old_ce-new_ce),old_projection_difference=float((old_expected-new_expected).abs().max()),
            fixed_branch_derivative_errors=derivative_errors,unchanged_slot_loss=mismatched,
            unchanged_slot_interpretation='different joint hypothesis when a layer permutes; equality not required'))
    write(RUN/'B2/periodic_slot_contract.json',dict(result='PASS',checks=checks,
        interpretation='Changing the angle representative requires the corresponding whole-layer slot permutation. Fixed slots with a changed representative describe a different joint hypothesis; their loss need not be continuous.',
        algorithm_changed=False,GT_based_prediction_winding_not_added=True,
        limitation='Original C1 decoding and supervision are retained; near-boundary learning difficulty is a model limitation to report, not removed by label-dependent inference.'))
    print('PERIODIC_SLOT_CONTRACT_PASS',max(r['error'] for r in checks))

if __name__=='__main__':main()
