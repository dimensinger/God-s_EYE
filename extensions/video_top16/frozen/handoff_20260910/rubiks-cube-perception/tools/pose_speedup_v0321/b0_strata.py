"""Descriptive public-tune angle strata; no online decision uses labels."""
import numpy as np
from tools.pose_mixed_joint.geometry_adapter import geometry
from .common import OLD,RUN,read,write

def main():
    outputs=np.load(RUN/'B0/parent_outputs.npz')
    labels=np.load(OLD/'phase04/C1/tune.npz')
    raw=outputs['raw_angles'];pred=np.degrees(np.arctan2(raw[...,0],raw[...,1])/4)
    lengths=np.linalg.norm(raw,axis=-1);sym=np.asarray(read(RUN/'B0/symmetry_selection.json')['selected'])
    A=np.degrees(labels['angles']);Y=labels['Y'];M=labels['mask'];X=labels['X']
    target=A[np.arange(256)[:,None],sym]
    error=np.abs((pred-target+45)%90-45)
    selected=np.zeros((256,4),bool)
    for i in range(256):
        row=read(OLD/'phase04/C1/quality_selection/epoch_80/predictions'/f'{i:04d}.json')
        for event in row['candidate_trace']:
            if event.get('stage')=='full_check' and event.get('source')=='L0_retrieval':
                key=event.get('source_key','')
                if key.startswith('C0_group'):selected[i,int(key[-1])]=True
    # Most favorable complete group and whole-sample interpretation, reported only offline.
    all_errors=np.abs((pred[:,:,None,:]-A[:,None,:,:]+45)%90-45)
    flat=all_errors.max(-1).reshape(256,-1).argmin(-1);best_group=flat//8;best_sym=flat%8
    best_error=all_errors[np.arange(256),best_group,best_sym]
    groups=[]
    for g in range(4):
        for layer in range(2):
            bucket=np.digitize(np.abs(target[:,g,layer]),[2.,10.,25.],right=True)
            for b in range(4):
                for scope,keep in (('all_groups',np.ones(256,bool)),('retained_start_groups',selected[:,g])):
                    valid=(bucket==b)&keep
                    groups.append(dict(group=g,layer=layer,bin=('<=2','2-10','10-25','25-45')[b],scope=scope,
                        count=int(valid.sum()),error_median_deg=float(np.median(error[valid,g,layer])) if valid.any() else None,
                        predicted_near_zero_fraction=float((np.abs(pred[valid,g,layer])<=2).mean()) if valid.any() else None,
                        vector_length_quantiles=np.quantile(lengths[valid,g,layer],[0,.1,.5,.9,1]).tolist() if valid.any() else None))
    z=geometry().get_dynamic_corners('z',0.,0.)[:,2]
    frames=[]
    for i in range(256):
        used=Y[i,0,M[i]];corners=used[(used>=0)&(used<8)]
        centers=int((X[i,:,6].astype(bool)&M[i]).sum());extras=int((used==14).sum())
        frames.append(dict(frame_index=i,points=int(M[i].sum()),centers=min(centers,3),extras=extras,
            both_outer_layers=bool((z[corners]>0).any() and (z[corners]<0).any()),
            ce_aligned_any_joint5=bool((error[i].max(-1)<=5).any()),
            ce_aligned_any_joint10=bool((error[i].max(-1)<=10).any()),
            retained_joint5=bool(((error[i].max(-1)<=5)&selected[i]).any()),
            retained_joint10=bool(((error[i].max(-1)<=10)&selected[i]).any()),
            offline_best_joint5=bool(best_error[i].max()<=5),
            offline_best_joint10=bool(best_error[i].max()<=10),
            offline_best_joint_error_deg=float(best_error[i].max()),
            selected_group_count=int(selected[i].sum())))
    by_inputs={}
    for key in ('points','centers','extras','both_outer_layers'):
        by_inputs[key]={}
        for value in sorted(set(r[key] for r in frames)):
            subset=[r for r in frames if r[key]==value]
            by_inputs[key][str(value)]=dict(count=len(subset),joint5=sum(r['ce_aligned_any_joint5'] for r in subset),
                joint10=sum(r['ce_aligned_any_joint10'] for r in subset),
                retained_joint5=sum(r['retained_joint5'] for r in subset),retained_joint10=sum(r['retained_joint10'] for r in subset),
                offline_best_joint5=sum(r['offline_best_joint5'] for r in subset),offline_best_joint10=sum(r['offline_best_joint10'] for r in subset))
    write(RUN/'B0/angle_strata.json',dict(public_tune_rows=256,groups=groups,by_inputs=by_inputs,frames=frames,
          offline_best_joint5=int((best_error.max(-1)<=5).sum()),offline_best_joint10=int((best_error.max(-1)<=10).sum()),
          retained_joint5=sum(r['retained_joint5'] for r in frames),retained_joint10=sum(r['retained_joint10'] for r in frames),
          offline_best_label='GT-favorable entire group and symmetry, not online accuracy',
          retained_scope='groups entering initial full checks, not a new GT-based choice',holdout192_read=False))

if __name__=='__main__':main()
