"""Offline C0 tune diagnostics; never used inside prediction or checkpoint selection."""
import json
import argparse
import numpy as np
import torch
from .phase00 import RUN
from .phase01 import write
from .phase04_train import SetProposal,tensors as c0_tensors,losses as c0_losses
from .phase04_c1_train import tensors as c1_tensors,losses as c1_losses
from .c0_proposal import ProposalIndex

OUT=RUN/'phase04/C0'


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--variant',choices=('C0','C1'),default='C0')
    args=parser.parse_args()
    global OUT
    OUT=RUN/'phase04'/args.variant
    torch.set_num_threads(1)
    data=(c1_tensors if args.variant=='C1' else c0_tensors)(OUT/'tune.npz')
    net=SetProposal()
    checkpoint=OUT/'selected_by_quality.pt'
    net.load_state_dict(torch.load(checkpoint if checkpoint.is_file() else OUT/'best.pt',
                                   map_location='cpu',weights_only=True))
    net.eval()
    with torch.no_grad():
        logits,angle=net(data[0],data[2])
        if args.variant=='C1':
            _,chosen,symmetry=c1_losses(net,data,dict(correspondence=1.,periodic_angle=.2,projection=.1))
        else:
            _,chosen,_=c0_losses(net,data,dict(correspondence=1.,periodic_angle=.2,projection=.1))
            symmetry=torch.zeros_like(chosen)
    logits=logits.numpy();angle=angle.numpy();X,Y,M,A,_=(t.numpy() for t in data)
    class_counts={'vertex':dict(total=0,correct=0),
                  'center':dict(total=0,correct=0),
                  'unmatched':dict(total=0,correct=0)}
    group_used=np.zeros(4,int);correct_by_frame=[];angles=[]
    for i in range(len(X)):
        group=int(chosen[i]);group_used[group]+=1
        matches=ProposalIndex.assignments(logits[i,:,group,:],X[i],M[i])
        predicted=np.full(int(M[i].sum()),14,int)
        for point,slot,_ in matches:predicted[point]=slot
        sym=int(symmetry[i])
        truth=(Y[i,sym] if args.variant=='C1' else Y[i])[:len(predicted)]
        correct_by_frame.append(float(np.mean(predicted==truth)) if len(truth) else None)
        for point,(a,b) in enumerate(zip(predicted,truth)):
            kind='unmatched' if b==14 else ('vertex' if b<8 else 'center')
            class_counts[kind]['total']+=1
            class_counts[kind]['correct']+=int(a==b)
        decoded=np.arctan2(angle[i,group,:,0],angle[i,group,:,1])/4
        desired=A[i,sym] if args.variant=='C1' else A[i]
        delta=(decoded-desired+np.pi/4)%(np.pi/2)-np.pi/4
        angles.extend(np.abs(np.degrees(delta)).tolist())
    prediction=[json.loads((OUT/'predictions'/f'{i:04d}.json').read_text()) for i in range(64)]
    p3p=[row['proposal_details'].get('p3p_calls',0) for row in prediction]
    roots=[row['proposal_details'].get('raw_roots',0) for row in prediction]
    returned=[len(row['prediction']['candidates']) if row['prediction'] else 0 for row in prediction]
    write(OUT/'diagnostics.json',dict(tune_rows=len(X),
          selected_group_usage=group_used.tolist(),
          per_class_correspondence=class_counts,
          per_frame_correspondence_accuracy_mean=float(np.mean([x for x in correct_by_frame if x is not None])),
          periodic_angle_absolute_error_deg=dict(p50=float(np.percentile(angles,50)),
                                                 p90=float(np.percentile(angles,90))),
          dev64=dict(p3p_calls_distribution={str(k):p3p.count(k) for k in sorted(set(p3p))},
                     raw_root_distribution={str(k):roots.count(k) for k in sorted(set(roots))},
                     returned_candidate_mean=float(np.mean(returned))),
          limitation='Tune diagnostics use labels offline; dev64 counts use saved observation-only predictions.'))

if __name__=='__main__':main()
