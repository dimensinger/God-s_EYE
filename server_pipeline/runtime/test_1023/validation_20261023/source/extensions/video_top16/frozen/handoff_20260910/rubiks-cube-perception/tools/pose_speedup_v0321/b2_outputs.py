"""Archive batch-one model outputs for each completed scheduled checkpoint."""
import numpy as np
import torch
from tools.pose_speedup_v031.c0_proposal import ProposalIndex
from .common import OLD,RUN,read,write,digest

def main():
    torch.set_num_threads(1)
    parent=np.load(RUN/'B0/parent_outputs.npz');labels=np.load(OLD/'phase04/C1/tune.npz')
    X=parent['X'];M=parent['mask'];sym=np.asarray(read(RUN/'B0/symmetry_selection.json')['selected'])
    target=np.degrees(labels['angles'])[np.arange(256)[:,None],sym]
    report={}
    for name in ('LA_CTRL_ANGLE','LA_GEO'):
        chosen=read(RUN/'B2'/name/'selected.json');items=[]
        for checkpoint in sorted((RUN/'B2'/name/'checkpoints').glob('epoch_*.pt')):
            index=ProposalIndex(checkpoint);logits=[];angles=[]
            with torch.no_grad():
                for x,m in zip(X,M):
                    p,a=index.net(torch.from_numpy(x[None]),torch.from_numpy(m[None]));logits.append(p[0].numpy());angles.append(a[0].numpy())
            logits=np.asarray(logits);angles=np.asarray(angles)
            assert np.array_equal(logits,parent['logits'])
            destination=checkpoint.parent.parent/'evaluation'/checkpoint.stem
            np.savez_compressed(destination/'raw_outputs.npz',logits=logits,raw_angles=angles)
            pred=np.degrees(np.arctan2(angles[...,0],angles[...,1])/4);error=np.abs((pred-target+45)%90-45)
            strata=[]
            for g in range(4):
                for layer in range(2):
                    bins=np.digitize(np.abs(target[:,g,layer]),[2,10,25],right=True)
                    for b in range(4):
                        ids=bins==b
                        strata.append(dict(group=g,layer=layer,bin=b,count=int(ids.sum()),
                            median_error_deg=float(np.median(error[ids,g,layer])) if ids.any() else None,
                            predicted_near_zero_fraction=float(np.mean(np.abs(pred[ids,g,layer])<=2)) if ids.any() else None))
            info=dict(checkpoint=str(checkpoint),checkpoint_digest=digest(checkpoint),frozen_logits_exact=True,
                ce_aligned_any_joint5=int((error.max(-1)<=5).any(-1).sum()),ce_aligned_any_joint10=int((error.max(-1)<=10).any(-1).sum()),
                angle_strata=strata,vector_length_quantiles=np.quantile(np.linalg.norm(angles,axis=-1),[0,.1,.5,.9,1]).tolist())
            write(destination/'raw_output_summary.json',info);items.append(info)
        report[name]=dict(checkpoints=items,selected_epoch=chosen['selected']['epoch'])
    write(RUN/'B2/raw_output_index.json',report)
    print('B2_RAW_OUTPUTS_COMPLETE')

if __name__=='__main__':main()
