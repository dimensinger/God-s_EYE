"""Independent structure, source, geometry and point-count audit of the frozen512."""
import hashlib,json,collections
from pathlib import Path
import numpy as np
from .common import RUN,load,dump,status
from .geometry_audit import main as audit_geometry
from tools.a192_pose_iou_validation.robust_d4_matching import match_class

def main():
    data=RUN/'p5/confirmation512_v1';out=data/'input_audit';out.mkdir(parents=True,exist_ok=False)
    frozen=json.loads((RUN/'p5/frozen_balanced_solver.json').read_text())
    for source,digest in frozen['source_versions'].items():
        assert hashlib.sha256(Path(source).read_bytes()).hexdigest()==digest,'Frozen source changed: '+source
    obs=load(data/'observations.jsonl');truth=load(data/'hidden_gt.jsonl');lineage=load(data/'error_lineage.jsonl')
    ids=[r['frame_key'] for r in obs]
    assert len(obs)==len(truth)==len(lineage)==len(set(ids))==512
    assert ids==[r['frame_key'] for r in truth]==[r['frame_key'] for r in lineage]
    totals={k:dict(gt=0,pred=0,correct5=0) for k in ('center','vertex')};patterns=collections.Counter()
    finite=True;one_roi=True;empty=0;blocked=0;frame_errors=[]
    for record,g in zip(obs,truth):
        one_roi &= len(record.get('observed_rois',[]))==1
        nv,nc=len(record['vertices_xy']),len(record['centers_xy']);patterns[str((nv,nc))]+=1
        empty+=nv+nc==0;blocked+=nv<4 or nc==0;miss=extra=0
        for kind,xy,vis,field in (('center','centers_xy','visible_centers','centers_xy'),
            ('vertex','corners_xy','visible_corners','vertices_xy')):
            target=np.asarray(g['scene'][xy],float)[np.asarray(g['scene'][vis],bool)].reshape(-1,2)
            measured=np.asarray(record[field],float).reshape(-1,2)
            finite &= np.isfinite(target).all() and np.isfinite(measured).all()
            matched=match_class(measured,target,3.,correct_radius_px=5.).correct_count
            totals[kind]['gt']+=len(target);totals[kind]['pred']+=len(measured);totals[kind]['correct5']+=matched
            miss+=len(target)-matched;extra+=len(measured)-matched
        frame_errors.append((miss,extra))
    assert finite and one_roi
    comparison=json.loads((data/'comparison.json').read_text());rates={}
    for kind,values in totals.items():
        values['missing5']=values['gt']-values['correct5'];values['extra5']=values['pred']-values['correct5']
        reference=comparison['full_real_reference_5px'][kind]
        made_missing=values['missing5']/max(1,values['gt']);made_extra=values['extra5']/max(1,values['gt'])
        rates[kind]=dict(missing_per_gt=made_missing,extra_per_gt=made_extra,
            reference_missing=reference['missing_per_gt'],reference_extra=reference['extra_per_gt'],
            within_0p6pp=abs(made_missing-reference['missing_per_gt'])<=.006 and abs(made_extra-reference['extra_per_gt'])<=.006)
    audit_geometry(data,out)
    geometry=json.loads((out/'geometry_summary.json').read_text())
    independence=json.loads((data/'independence_checks.json').read_text())
    passed=geometry['conflict_points']==0 and geometry['max_projection_error_px']<1e-6 and independence['seed_overlap']==0 and independence['exact_pose_overlap']==0
    summary=dict(passed=passed,frames=512,unique_ids=512,sources_frozen=True,finite_coordinates=bool(finite),
        single_roi=bool(one_roi),zero_observation_frames=empty,legacy_entry_blocked=blocked,
        point_compositions=dict(patterns),point_totals=totals,rate_comparison=rates,
        visibility_conflicts=geometry['conflict_points'],independence=independence,
        error_free_frame_fraction=sum(a==0 and b==0 for a,b in frame_errors)/512,
        caveat='Matching-rate checks are descriptive. No redrawing permitted based on stochastic rates or solver performance.')
    dump(out/'summary.json',summary)
    status('p5','INPUT_AUDIT_PASSED' if passed else 'INPUT_AUDIT_FAILED',frames=512,
        input=str(data),legacy_entry_blocked=blocked,solver_runs=0,default_replaced=False)
    print(json.dumps(summary),flush=True)
    if not passed: raise SystemExit(1)
if __name__=='__main__': main()
