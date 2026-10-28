"""Offline true-correspondence rank and local-fit diagnostics, never solver inputs."""
import json
from pathlib import Path
import numpy as np
from scipy.optimize import least_squares
from .common import RUN,load,dump,csv_rows
from .geometry_audit import canonical_gt,mappings
from tools.a192_pose_iou_validation.d4_adapter import _modules
from tools.a192_pose_iou_validation.robust_d4_refine import project_state
from tools.a192_pose_iou_validation.robust_d4_matching import robust_vector_residual
S=np.array([np.radians(1.)]*3+[.03]*3+[np.radians(1.)]*2)

def projected(q,K,geometry,ids):
    v,c=project_state(q,K,geometry)
    return np.vstack((v[ids[0]],c[ids[1]]))
def jacobian(q,K,geometry,ids):
    columns=[]
    for j in range(8):
        step=np.zeros(8);step[j]=S[j]*1e-4
        plus=projected(q+step,K,geometry,ids)
        minus=projected(q-step,K,geometry,ids)
        columns.append(((plus-minus)/(3.*2e-4)).ravel())
    return np.column_stack(columns)
def spectrum(J):
    if not J.shape[0]: return np.zeros(8),0
    _,s,vt=np.linalg.svd(J,full_matrices=True)
    assert vt.shape==(8,8)
    rank=int(sum(s>max(float(s[0])*1e-8,1e-10)))
    return np.pad(s,(0,8-len(s))),rank

def main():
    data=Path(json.loads((RUN/'execution_inputs.json').read_text())['active_data'])
    gm={r['frame_key']:r['scene'] for r in load(data/'hidden_gt.jsonl')}
    lm={r['frame_key']:r for r in load(data/'error_lineage.jsonl')}
    selected=set(json.loads((RUN/'p1/paired_conditions_manifest.json').read_text())['frame_keys'])
    geometry=_modules()[2];rows=[];fits=[];rng=np.random.default_rng(2026092333)
    for o in load(data/'observations.jsonl'):
        k=o['frame_key'];g=gm[k];K=np.asarray(g['K'],float);q=canonical_gt(g)
        maps,error=mappings(g,q,geometry);ideal=[];retained=[];targets=[]
        for kind,mp,mask,coord in zip(('vertex','center'),maps,
                ('visible_corners','visible_centers'),('corners_xy','centers_xy')):
            original=np.flatnonzero(g[mask]);ids=mp[original];ideal.append(ids)
            events=lm[k]['kinds'][kind]['matched']
            ordinals=np.array([e['gt_index'] for e in events],int)
            retained.append(ids[ordinals])
            truth=np.asarray(g[coord])[original]
            targets.extend((truth[e['gt_index']]+e['residual_full_px']).tolist() for e in events)
        si,ri=spectrum(jacobian(q,K,geometry,ideal))
        sr,rr=spectrum(jacobian(q,K,geometry,retained))
        row=dict(frame_key=k,observed_vertices=len(o['vertices_xy']),observed_centers=len(o['centers_xy']),
            annotated_true_points=sum(map(len,ideal)),retained_true_points=sum(map(len,retained)),
            ideal_rank=ri,retained_rank=rr,retained_nullity=8-rr,
            original_entry_eligible=len(o['vertices_xy'])>=4 and len(o['centers_xy'])>=1,
            singular_values=json.dumps(sr.tolist()),diagnostic_only=True)
        rows.append(row)
        if k not in selected or not targets: continue
        target=np.asarray(targets).reshape(-1,2);calls=[0]
        def residual(state):
            calls[0]+=1
            deltas=projected(state,K,geometry,retained)-target
            return np.concatenate([robust_vector_residual(d,3.,saturation_radius_px=3.) for d in deltas])
        q0=q+2*S*rng.normal(size=8);before=float(np.sum(residual(q0)**2))
        lower=q-10*S;upper=q+10*S;lower[5]=max(lower[5],.05)
        q0=np.clip(q0,lower+1e-10,upper-1e-10)
        result=least_squares(residual,q0,bounds=(lower,upper),x_scale=S,max_nfev=20)
        after=float(np.sum(residual(result.x)**2))
        fits.append(dict(frame_key=k,diagnostic_only=True,gt_neighborhood_initialization=True,
            true_correspondence=True,before_cost=before,after_cost=after,
            residual_calls=calls[0],nfev=int(result.nfev),optimizer_success=bool(result.success),
            bounded_neighborhood='GT +/-10 scaled units; not an online constraint',rank=rr))
    csv_rows(RUN/'p1/observability_audit.csv',rows)
    dump(RUN/'p1/oracle_local_adjustment.json',fits)
    blocked=[r for r in rows if not r['original_entry_eligible']]
    summary=dict(frames=len(rows),blocked=len(blocked),
        blocked_retained_rank8=sum(r['retained_rank']==8 for r in blocked),
        blocked_retained_rank7=sum(r['retained_rank']==7 for r in blocked),
        blocked_retained_rank_le6=sum(r['retained_rank']<=6 for r in blocked),
        all_rank8=sum(r['retained_rank']==8 for r in rows),oracle_fits=len(fits),
        oracle_nonincreasing=sum(r['after_cost']<=r['before_cost']+1e-8 for r in fits),
        caveat='Local rank with true correspondences is diagnostic, not proof of global uniqueness or recovery.')
    dump(RUN/'p1/observability_summary.json',summary); print(json.dumps(summary),flush=True)
if __name__=='__main__': main()
