"""Reconstruct recorded root filtering only; never rerun P3P or refinement."""
import numpy as np
from tools.pose_speedup_v031.c0_proposal import ProposalIndex
from tools.pose_speedup_v031.phase04_data import encode_observation
from tools.pose_speedup_v031.phase01 import common_axis_state
from tools.pose_speedup_v032.known_geometry_control import denoise
from tools.pose_mixed_joint.geometry_adapter import geometry
from .common import OLD,PREVIOUS,RUN,TUNE,read,write,rows

def main():
    obs=rows(TUNE/'observations.jsonl',64);truth=rows(TUNE/'hidden_gt.jsonl',64)
    outputs=np.load(RUN/'B0/parent_outputs.npz');labels=np.load(OLD/'phase04/C1/tune.npz')
    canonical=np.load(OLD/'phase04/C0/tune.npz')['Y'];total=0
    for mode in ('PT','TP','TT','TT_denoised_failures'):
        for path in sorted((RUN/'B0/offline_oracle'/mode).glob('*.json')):
            row=read(path);i=row['frame_index'];record=obs[i]
            if mode=='TT_denoised_failures':
                q,_=common_axis_state(truth[i]['scene']);record,_=denoise(record,q,canonical[i])
            x,m,_,_=encode_observation(record);n=int(m.sum())
            xy=np.asarray([p['xy_full'] for kind in ('vertex','center') for p in record['observed_rois'][0]['points'][kind]])[:n]
            K=np.asarray(record['K']);root_rows=[];calls=iter(row['proposal_details'].get('system_calls',[]))
            for group in row['proposal_details'].get('groups',[]):
                if 'triple' not in group:continue
                call=next(calls);g=group['group'];angles=np.radians(group['angles_deg'])
                xyz=np.vstack((geometry().get_dynamic_corners('z',*group['angles_deg']),geometry().CENTERS_3D))
                if mode=='PT':matches=ProposalIndex.assignments(outputs['logits'][i,:,g],x,m)
                else:
                    y=labels['Y'][i,row['selected_symmetry'][g]]
                    matches=[(j,int(slot),1.) for j,slot in enumerate(y[:n]) if 0<=slot<14]
                for k,root in enumerate(call['roots']):
                    q=np.r_[root['rvec'],root['tvec'],angles]
                    score=ProposalIndex.cheap_score(q,xyz,matches,xy,K)
                    root_rows.append(dict(group=g,root_index=k,q=q.tolist(),score=float(score) if np.isfinite(score) else None,
                        reason='PENDING' if np.isfinite(score) else 'NONPOSITIVE_DEPTH'))
            legal=sorted([r for r in root_rows if r['score'] is not None],key=lambda r:r['score']);kept=[]
            for root in legal:
                q=np.asarray(root['q'])
                if len(kept)>=4:root['reason']='NOT_REACHED_AFTER_FOUR';continue
                if any(np.linalg.norm(q[:6]-np.asarray(k['q'])[:6])<.015 and np.linalg.norm(q[6:]-np.asarray(k['q'])[6:])<.02 for k in kept):
                    root['reason']='DUPLICATE';continue
                root['reason']='SELECTED';kept.append(root)
            initial=[e for e in row['candidate_trace'] if e['stage']=='full_check' and e.get('source')=='L0_retrieval']
            assert len(kept)==len(initial),(mode,i,len(kept),len(initial))
            for root,event in zip(kept,initial):
                assert event['source_key']==f"C0_group{root['group']}"
                if event.get('accepted'):assert np.allclose(event['q'],root['q'],atol=1e-7,rtol=0),(mode,i)
            write(RUN/'B0/root_filter_records'/mode/path.name,dict(frame_index=i,roots=root_rows,
                selected_roots=len(kept),matches_saved_start_trace=True,p3p_rerun=False,refinement_rerun=False))
            total+=1
    write(RUN/'B0/root_filter_records/summary.json',dict(reconstructed_cases=total,
        PP_reused_evidence=str(PREVIOUS/'phase01/root_selection_audit.json'),
        PP_complete_trace_parity='B0/output_contract.json',all_selected_start_traces_match=True,
        p3p_rerun=False,refinement_rerun=False))
    print('ROOT_RECORDS',total)

if __name__=='__main__':main()
