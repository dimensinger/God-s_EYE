"""Apply exactly the same label-aware symmetry diagnostic to both checkpoints."""
import numpy as np
import torch
from .phase00 import RUN
from .phase01 import write
from .phase04_train import SetProposal
from .phase04_c1_train import tensors,losses
from .c0_proposal import ProposalIndex

ROOT=RUN/'phase04'


def evaluate(name,data):
    model=SetProposal()
    selected=ROOT/name/'selected_by_quality.pt'
    model.load_state_dict(torch.load(selected if selected.is_file() else ROOT/name/'best.pt',
                                     map_location='cpu',weights_only=True))
    model.eval()
    with torch.no_grad():
        logits,angle=model(data[0],data[2])
        _,groups,syms=losses(model,data,dict(correspondence=1.,periodic_angle=.2,projection=.1))
    X,Y,M,A,_=[x.numpy() for x in data]
    logits=logits.numpy();angle=angle.numpy()
    counts={k:dict(total=0,correct=0) for k in ('vertex','center','unmatched')}
    angle_errors=[]
    for i in range(len(X)):
        group=int(groups[i]);sym=int(syms[i]);target=Y[i,sym]
        matches=ProposalIndex.assignments(logits[i,:,group,:],X[i],M[i])
        result=np.full(int(M[i].sum()),14,int)
        for point,slot,_ in matches:result[point]=slot
        for a,b in zip(result,target[:len(result)]):
            kind='unmatched' if b==14 else ('vertex' if b<8 else 'center')
            counts[kind]['total']+=1;counts[kind]['correct']+=int(a==b)
        inferred=np.arctan2(angle[i,group,:,0],angle[i,group,:,1])/4
        delta=(inferred-A[i,sym]+np.pi/4)%(np.pi/2)-np.pi/4
        angle_errors.extend(np.abs(np.degrees(delta)).tolist())
    return dict(class_accuracy=counts,angle_absolute_error_deg={
        'p50':float(np.percentile(angle_errors,50)),'p90':float(np.percentile(angle_errors,90))},
        group_usage=np.bincount(groups.numpy(),minlength=4).tolist(),
        symmetry_usage=np.bincount(syms.numpy(),minlength=8).tolist())


def main():
    torch.set_num_threads(1)
    data=tensors(ROOT/'C1/tune.npz')
    result={name:evaluate(name,data) for name in ('C0','C1')}
    result['method']='Both checkpoints use the same tune256 inputs, eight equivalent whole-sample target sets, and offline label-aware best group/symmetry selection. Not an online accuracy measure.'
    write(ROOT/'symmetry_fair_diagnostic.json',result)

if __name__=='__main__':main()
