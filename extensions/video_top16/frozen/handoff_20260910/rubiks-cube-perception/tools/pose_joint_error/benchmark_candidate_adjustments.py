"""Offline cost/risk probe; no final-candidate adjustment added to production."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['OMP_NUM_THREADS']='1'
import json
import time
import cv2
import numpy as np
from scipy.optimize import minimize_scalar
from core.utils import cube_model as geometry
from tools.a192_pose_iou_validation.robust_d4_refine import refine_state,project_state
from tools.a192_pose_iou_validation.robust_d4_matching import match_class,match_anonymous
from tools.a192_pose_iou_validation.periodic_angles import canonicalize_q_angles
from tools.pose_joint_error.reevaluate_four_conditions import RUN,read

def middle_adjust(q,centers,K):
    if not len(centers):return q.copy(),0
    R=cv2.Rodrigues(q[:3])[0];calls=0
    def state(delta):
        result=q.copy();result[:3]=cv2.Rodrigues(R@cv2.Rodrigues(np.array([0.,0.,delta]))[0])[0].ravel()
        result[6]+=delta;result[7]-=delta
        return result
    def objective(delta):
        nonlocal calls
        calls+=1
        value=state(delta)
        pc=cv2.projectPoints(geometry.CENTERS_3D,value[:3],value[3:6],K,None)[0].reshape(-1,2)
        # Existing 3px plateau, anonymous matching, and dummy misses retained.
        return match_class(centers,pc,3.,saturation_radius_px=3.).cost
    grid=np.linspace(-np.pi/4,np.pi/4,37);values=[objective(d) for d in grid]
    i=int(np.argmin(values))
    fit=minimize_scalar(objective,bounds=(grid[max(0,i-1)],grid[min(36,i+1)]),method='bounded',options={'maxiter':25,'xatol':1e-5})
    choices=[(objective(0.),0.),(values[i],grid[i]),(fit.fun,fit.x)]
    best=min(choices,key=lambda x:(x[0],abs(x[1])))
    return canonicalize_q_angles(state(best[1])),calls

def quality(q,v,c,K):
    pv,pc=project_state(q,K,geometry)
    m=match_anonymous(v,c,pv,pc,3.,3.,saturation_radius_px=3.,correct_radius_px=5.)
    return dict(support=m.vertices.correct_count+m.centers.correct_count,cost=m.cost_per_observation)

def main():
    cv2.setNumThreads(1)
    obs={r['frame_key']:r for r in read(RUN/'p2/confirmation/J_empirical_v1/observations.jsonl')}
    preds=read(RUN/'p6/solve_B0/predictions.jsonl')
    # Predetermined uniform indices; no accuracy-based or failure-based filtering.
    selected=[preds[i] for i in np.linspace(0,511,32,dtype=int)]
    out=RUN/'p6/candidate_adjustment_cost_v1';out.mkdir(exist_ok=False)
    rows=[]
    with (out/'rows.jsonl').open('w',encoding='utf-8') as f:
        for index,record in enumerate(selected):
            o=obs[record['frame_key']];v=np.asarray(o['vertices_xy']).reshape(-1,2);c=np.asarray(o['centers_xy']).reshape(-1,2);K=np.asarray(o['K'])
            frame=dict(frame_key=record['frame_key'],candidates=[])
            for candidate in record['candidates']:
                q=np.r_[candidate['rvec'],candidate['tvec'],np.radians([candidate['theta1_deg'],candidate['theta2_deg']])]
                before=quality(q,v,c,K);entry=dict(rank=candidate['rank'],source=candidate['source'],before=before)
                modes=['full_old','full_periodic','middle'] if index%2==0 else ['middle','full_periodic','full_old']
                for mode in modes:
                    start=time.perf_counter()
                    if mode=='middle':updated,nfev=middle_adjust(q,c,K)
                    else:
                        result=refine_state(q,v,c,K,geometry,vertex_sigma=3.,center_sigma=3.,saturation_radius_px=3.,correct_radius_px=5.,max_outer=3,max_nfev=20,periodic_angles=mode=='full_periodic')
                        updated=result.q;nfev=result.function_evaluations
                    elapsed=(time.perf_counter()-start)*1000
                    entry[mode]=dict(ms=elapsed,nfev=nfev,after=quality(updated,v,c,K),q=updated.tolist())
                    if mode=='middle':
                        a,_=project_state(q,K,geometry);b,_=project_state(updated,K,geometry)
                        entry[mode]['max_corner_set_change_px']=float(np.linalg.norm(a[:,None]-b[None,:],axis=2).min(1).max())
                frame['candidates'].append(entry)
            rows.append(frame);f.write(json.dumps(frame)+'\n');f.flush()
            print('frames',index+1,flush=True)
    def stats(values):
        return dict(n=len(values),p50_ms=float(np.quantile(values,.5)),p95_ms=float(np.quantile(values,.95)),max_ms=float(max(values))) if values else dict(n=0)
    entries=[c for r in rows for c in r['candidates']]
    summary=dict(frames=len(rows),candidates=len(entries),selection='32 uniformly spaced frame indices among 512, no GT used; one serial CPU process, cv2 and BLAS single-threaded; alternating order; includes complete per-candidate refinement call, excludes geometry judge',modes={})
    for mode in ['full_old','full_periodic','middle']:
        summary['modes'][mode]=dict(per_candidate=stats([c[mode]['ms'] for c in entries]),
            all16_per_frame=stats([sum(c[mode]['ms'] for c in r['candidates']) for r in rows]),
            local_fill_only_per_frame=stats([sum(c[mode]['ms'] for c in r['candidates'] if c['source']=='local_fill') for r in rows]),
            support_increased=sum(c[mode]['after']['support']>c['before']['support'] for c in entries),
            support_decreased=sum(c[mode]['after']['support']<c['before']['support'] for c in entries),
            cost_increased=sum(c[mode]['after']['cost']>c['before']['cost']+1e-8 for c in entries))
    summary['max_middle_corner_set_change_px']=max(c['middle']['max_corner_set_change_px'] for c in entries)
    (out/'summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8');print(json.dumps(summary,indent=2))

if __name__=='__main__':main()
