"""Offline known-geometry control; not the formal four-group TT experiment."""
from pathlib import Path
import copy
import hashlib
import json
import cv2
import numpy as np
from tools.pose_speedup_v031.c0_proposal import ProposalIndex
from tools.pose_speedup_v031.phase04_data import encode_observation
from tools.pose_speedup_v031.phase01 import common_axis_state, write
from tools.pose_speedup_v031.phase01_eval import predict_traced, judge
from tools.pose_mixed_joint.geometry_adapter import geometry
from tools.a192_pose_iou_validation.robust_d4_refine import project_state
ROOT = Path(__file__).resolve().parents[2]
OLD = ROOT/'artifacts/pose_speedup_v031/20260926_run001'
RUN = ROOT/'artifacts/pose_speedup_v032/20260926_run001'
OUT = RUN/'phase01/offline_oracle/known_geometry_control'

def records(path):
    return [json.loads(s) for s in path.read_text(encoding='utf-8').splitlines() if s.strip()]

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

class KnownGeometry:
    def __init__(self, q, labels):
        self.q = q.copy()
        self.labels = labels.copy()
        self.last_details = {}
    def propose(self, record, top=4):
        _, mask, _, _ = encode_observation(record)
        points = record['observed_rois'][0]['points']
        xy = np.asarray([p['xy_full'] for kind in ('vertex','center') for p in points[kind]],float)[:int(mask.sum())]
        matches = [(i,int(j),1.) for i,j in enumerate(self.labels[:len(xy)]) if 0<=j<14]
        g = geometry(); K = np.asarray(record['K'],float)
        xyz = np.vstack((g.get_dynamic_corners('z',*np.degrees(self.q[6:])),g.CENTERS_3D))
        triple = ProposalIndex.triple(matches,xyz,xy)
        self.last_details = dict(p3p_calls=0, matches=matches, selected_triple=triple,
                                 roots=[], angles_deg=np.degrees(self.q[6:]).tolist())
        if triple is None:
            self.last_details['status']='NO_NONDEGENERATE_TRUE_TRIPLE'
            return []
        self.last_details['p3p_calls']=1
        n,rr,tt = cv2.solveP3P(np.asarray([xyz[j] for _,j,_ in triple],np.float64),
            np.asarray([xy[i] for i,_,_ in triple],np.float64),K,None,flags=cv2.SOLVEPNP_P3P)
        raw=[]
        for root,(r,t) in enumerate(zip(rr,tt)):
            q=np.r_[np.asarray(r).ravel(),np.asarray(t).ravel(),self.q[6:]]
            score=ProposalIndex.cheap_score(q,xyz,matches,xy,K)
            self.last_details['roots'].append(dict(root=root,q=q.tolist(),score=score if np.isfinite(score) else None))
            if np.isfinite(score): raw.append((score,q,root))
        raw.sort(key=lambda item:item[0]); kept=[]
        for item in raw:
            q=item[1]
            if any(np.linalg.norm(q[:6]-old[1][:6])<.015 and np.linalg.norm(q[6:]-old[1][6:])<.02 for old in kept): continue
            kept.append(item)
            if len(kept)>=min(top,4): break
        self.last_details.update(status='OK',system_returned_roots=int(n),selected_starts=len(kept))
        return [dict(rank=rank,candidate_id=hashlib.sha1(q.tobytes()).hexdigest()[:16],
            rvec=q[:3].tolist(),tvec=q[3:6].tolist(),axis='z',
            theta1_deg=float(np.degrees(q[6])),theta2_deg=float(np.degrees(q[7])),
            source='OFFLINE_TRUE_GEOMETRY',source_key=f'canonical_root{root}')
            for rank,(score,q,root) in enumerate(kept,1)]

def denoise(record,q,labels):
    result=copy.deepcopy(record)
    clean=np.vstack(project_state(q,np.asarray(record['K'],float),geometry()))
    box=np.asarray(record['observed_rois'][0]['roi'],float)
    size=np.maximum(box[2:]-box[:2],1.)
    points=result['observed_rois'][0]['points']
    index=0; changed=0
    for kind in ('vertex','center'):
        for point in points[kind]:
            if index<len(labels) and 0<=labels[index]<14:
                xy=clean[int(labels[index])]
                point['xy_full']=xy.tolist()
                point['xy_roi_norm']=((xy-box[:2])/size).tolist()
                if 'xy_roi' in point: point['xy_roi']=(xy-box[:2]).tolist()
                changed+=1
            index+=1
    assert [len(points[k]) for k in ('vertex','center')]==[len(record['observed_rois'][0]['points'][k]) for k in ('vertex','center')]
    assert result['observed_rois'][0]['roi']==record['observed_rois'][0]['roi']
    return result,changed

def run_case(i,kind,record,truth,q,labels,versions,cleaned=0):
    path=OUT/kind/f'{i:04d}.json'
    input_id=hashlib.sha256(json.dumps(record,sort_keys=True).encode()).hexdigest()
    if path.is_file():
        row=json.loads(path.read_text(encoding='utf-8'))
        if row['versions']!=versions or row['input_id']!=input_id:
            raise RuntimeError('Diagnostic input or implementation changed: '+str(path))
        return row
    index=KnownGeometry(q,labels)
    row=dict(frame_index=i,frame_key=record['frame_key'],variant='OFFLINE_KNOWN_GEOMETRY_'+kind,
        offline_oracle=True,formal_TT=False,versions=versions,input_id=input_id,
        points_denoised=cleaned,observed_points_added=0,error=None)
    try:
        pred,trace,stages=predict_traced(record,index)
        row.update(prediction=pred,candidate_trace=trace,stage_ms=stages,
                   proposal_details=index.last_details)
        assert index.last_details['p3p_calls']<=1
        assert pred.get('work_counts',{}).get('refined_starts',0)<=4
        row['judgment']=judge((row,truth))
    except Exception as exc:
        row['error']=dict(type=type(exc).__name__,message=str(exc))
    write(path,row)
    print('CASE_DONE',kind,i,row.get('judgment',{}).get('top16'),row['error'],flush=True)
    return row

def main():
    cv2.setNumThreads(1)
    manifest=json.loads((RUN/'phase00/baseline_manifest.json').read_text(encoding='utf-8'))
    for rel,expected in manifest['source_versions'].items():
        if digest(ROOT/rel)!=expected: raise RuntimeError('Parent changed: '+rel)
    protocol=RUN/'phase01/offline_oracle/known_geometry_protocol.json'
    versions={str(p.relative_to(ROOT)):digest(p) for p in [Path(__file__),protocol,
        OLD/'phase04/C0/tune.npz',OLD/'phase03/tune256/observations.jsonl',
        OLD/'phase03/tune256/hidden_gt.jsonl']}
    obs=records(OLD/'phase03/tune256/observations.jsonl')
    truth=records(OLD/'phase03/tune256/hidden_gt.jsonl')
    with np.load(OLD/'phase04/C0/tune.npz',allow_pickle=False) as d: labels=d['Y'].copy()
    noisy=[]; cleaned=[]
    for i in range(64):
        assert obs[i]['frame_key']==truth[i]['frame_key']
        q,_=common_axis_state(truth[i]['scene'])
        row=run_case(i,'noisy',obs[i],truth[i],q,labels[i],versions)
        noisy.append(row)
        if not row.get('judgment',{}).get('top16'):
            record,count=denoise(obs[i],q,labels[i])
            clean=run_case(i,'denoised_failure',record,truth[i],q,labels[i],versions,count)
            cleaned.append(clean)
    success=lambda rows: [r['frame_index'] for r in rows if r.get('judgment',{}).get('top16')]
    failures=lambda rows: [r['frame_index'] for r in rows if not r.get('judgment',{}).get('top16')]
    summary=dict(frames=64,noisy_successes=success(noisy),noisy_failures=failures(noisy),
        noisy_top16=len(success(noisy)),noisy_top1=sum(r.get('judgment',{}).get('top1',False) for r in noisy),
        denoised_failure_count=len(cleaned),denoised_successes=success(cleaned),
        denoised_still_failed=failures(cleaned),
        exceptions=[dict(frame_index=r['frame_index'],variant=r['variant'],error=r['error'])
                    for r in noisy+cleaned if r['error']],
        p3p_calls_max=max(r.get('proposal_details',{}).get('p3p_calls',0) for r in noisy+cleaned),
        refined_starts_max=max(r.get('prediction',{}).get('work_counts',{}).get('refined_starts',0) for r in noisy+cleaned),
        offline_oracle=True,formal_TT=False,online_improvement_claim=False,
        scope='Single canonical true-correspondence and true-angle control, one P3P call; not a C1-head aligned 2x2 matrix.',
        holdout192_read=False,production_changed=False)
    write(OUT/'summary.json',summary)
    print('COMPLETE',json.dumps(summary),flush=True)

if __name__=='__main__':
    main()
