"""Offline support accounting for saved starts, no refinement rerun."""
import numpy as np
from tools.pose_joint_error.run_p3_baseline import sub_observation
from tools.a192_pose_iou_validation.robust_d4_refine import match_state
from tools.a192_pose_iou_validation.candidate_visibility import ACTIVE_IMAGE
from tools.pose_mixed_joint.geometry_adapter import geometry
from tools.pose_speedup_v02 import layer_geometry,visibility_prepared
from .common import OLD,RUN,TUNE,read,write,rows

def main():
    observations=rows(TUNE/'observations.jsonl',64);result={}
    for name,folder in (('C1',RUN/'B0/parent_replay'),('LA_SELECT_T',RUN/'B1/LA_SELECT_T/predictions')):
        frames=[]
        for i,record in enumerate(observations):
            row=read(folder/f'{i:04d}.json');sub=sub_observation(record,record['observed_rois'][0])
            v=np.asarray(sub['vertices_xy']).reshape(-1,2);c=np.asarray(sub['centers_xy']).reshape(-1,2)
            K=np.asarray(sub['K']);groups={r['group']:r for r in row['proposal_details'].get('groups',[])}
            path=(OLD/'phase04/C1/quality_selection/epoch_80/judgments' if name=='C1' else RUN/'B1/LA_SELECT_T/judgments')/f'{i:04d}.json'
            failed=not read(path)['top16'];starts=[]
            token=ACTIVE_IMAGE.set(tuple(sub['image_size']))
            try:
                with layer_geometry.enabled(),visibility_prepared.enabled():
                    for event in row['candidate_trace']:
                        if event['stage']=='full_check' and event.get('source')=='L0_retrieval' and event.get('accepted'):
                            g=int(event['source_key'][-1]);triple={int(pair[0]) for pair in groups[g]['triple']}
                            m=match_state(np.asarray(event['q']),v,c,K,geometry(),3.,3.,saturation_radius_px=3.,correct_radius_px=5.)
                            used=[];supported=[]
                            for offset,part in ((0,m.vertices),(len(v),m.centers)):
                                for j,slot in enumerate(part.predicted_indices):
                                    if slot is not None:used.append(offset+j)
                                    if part.correct_flags[j]:supported.append(offset+j)
                            outside=[j for j in used if j not in triple]
                            starts.append(dict(group=g,matched_observations=used,outside_triple=len(outside),
                                outside_triple_correct5=sum(j not in triple for j in supported),
                                correct_support=m.vertices.correct_count+m.centers.correct_count,only_constructing_points=set(used)==triple))
                        elif event['stage']=='refinement' and starts:
                            starts[-1].update(evaluations=event.get('evaluations'),changed=event.get('changed'))
            finally:ACTIVE_IMAGE.reset(token)
            frames.append(dict(frame_index=i,final_failed=failed,starts=starts))
        result[name]=dict(frames=frames,start_count=sum(len(r['starts']) for r in frames),
            mean_outside_triple=float(np.mean([s['outside_triple'] for r in frames for s in r['starts']])),
            mean_outside_triple_correct5=float(np.mean([s['outside_triple_correct5'] for r in frames for s in r['starts']])),
            failed_only_triple_immediate_stops=sum(s['only_constructing_points'] and s.get('evaluations')==1 and not s.get('changed') for r in frames if r['final_failed'] for s in r['starts']))
    write(RUN/'B1/LA_SELECT_T/support_diagnostics.json',dict(variants=result,offline_only=True,refinement_rerun=False))
    print({k:{n:v[n] for n in ('start_count','mean_outside_triple','failed_only_triple_immediate_stops')} for k,v in result.items()})

if __name__=='__main__':main()
