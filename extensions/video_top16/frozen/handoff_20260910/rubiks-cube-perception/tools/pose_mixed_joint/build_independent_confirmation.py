"""Guarded fresh512 generation; never runs before full-development acceptance."""
import argparse,contextlib,hashlib,json,sys
from pathlib import Path
from .common import ROOT,RUN,load,dump
from .perspective_generator import corrected_generator_visibility

def main():
    p=argparse.ArgumentParser();p.add_argument('--variant',required=True,choices=('M_supplement','M_supplement_U'));a=p.parse_args()
    parent=RUN/'p4/full500_M_supplement_U_v1'
    selected=parent if a.variant=='M_supplement_U' else parent/'components/M_supplement'
    result=json.loads((selected/'summary.json').read_text())
    assert result['development_accuracy_pass'] and result['frames']==500 and not result['errors']
    assert json.loads((selected/'observation_audit.json').read_text())['passed']
    assert json.loads((RUN/'p4/continuation_integrity.json').read_text())['original_sources_unchanged']
    reservation=json.loads((RUN/'p5/seed_reservation.json').read_text())
    assert reservation['proposed_overlap_with_known_scenes']==0
    out=RUN/'p5/confirmation512_v1'
    if out.exists(): raise FileExistsError('Independent set already exists; do not redraw')
    cfg=json.loads((RUN/'p0/baseline_config.json').read_text())
    names=('mixed_supplement.py','generation_pool.py','mixed_initializers.py','mixed_refine.py',
           'vertex_only.py','portfolio.py','portfolio_cache.py','geometry_adapter.py','candidate_helpers.py')
    versions={n:hashlib.sha256((ROOT/'tools/pose_mixed_joint'/n).read_bytes()).hexdigest() for n in names}
    dump(RUN/'p5/frozen_solver.json',dict(variant=a.variant,legacy_config=cfg,source_versions=versions,
        selected_development_result=str(selected),seed_reservation=reservation,
        empty_input_policy='zero observations -> empty result, same for both algorithms',
        caveat='Independent simulation conditional on the frozen empirical error bank, not unseen real videos'))
    from tools.pose_joint_error import generate_realistic_joint_error_500 as gen
    previous=sys.argv[:]
    try:
        sys.argv=[gen.__file__,'--count','512','--geometry-seed',str(reservation['geometry_seed']),
                  '--error-seed',str(reservation['error_seed']),'--out',str(out)]
        with (RUN/'p5/generation_log.txt').open('w',encoding='utf-8') as log:
            with contextlib.redirect_stdout(log),corrected_generator_visibility(): gen.main()
    finally: sys.argv=previous
    observations=load(out/'observations.jsonl');truth=load(out/'hidden_gt.jsonl');lineage=load(out/'error_lineage.jsonl')
    assert len(observations)==len(truth)==len(lineage)==512
    for i,(o,g,e) in enumerate(zip(observations,truth,lineage)):
        assert o['frame_key']==g['frame_key']==e['frame_key']
        key='mjp_confirmation512_v1:%04d'%i
        o['frame_key']=g['frame_key']=e['frame_key']=key
    for name,rows in (('observations',observations),('hidden_gt',truth),('error_lineage',lineage)):
        gen.write_jsonl(out/(name+'.jsonl'),rows)
    def signature(scene):
        return json.dumps({k:scene[k] for k in ('K','rvec_gt','tvec_gt','axis','theta1_deg','theta2_deg')},sort_keys=True)
    known_seeds=set();known_poses=set()
    for item in reservation['inspected_files']:
        for row in load(Path(item['path'])):
            scene=row.get('scene',row)
            if 'seed' in scene: known_seeds.add(int(scene['seed']))
            if all(k in scene for k in ('K','rvec_gt','tvec_gt','axis','theta1_deg','theta2_deg')): known_poses.add(signature(scene))
    seeds={int(r['scene']['seed']) for r in truth};poses={signature(r['scene']) for r in truth}
    checks=dict(rows=512,unique_frame_keys=len({o['frame_key'] for o in observations}),
        unique_geometry_seeds=len(seeds),seed_overlap=len(seeds & known_seeds),
        exact_pose_overlap=len(poses & known_poses),geometry_seed_first=min(seeds),geometry_seed_last=max(seeds))
    assert checks['unique_frame_keys']==checks['unique_geometry_seeds']==512
    assert checks['seed_overlap']==checks['exact_pose_overlap']==0
    serialized=json.dumps(observations)
    assert all(word not in serialized for word in ('rvec_gt','tvec_gt','source_frame_id','physical_to_slot'))
    generated_cfg=json.loads((out/'config.json').read_text())
    generated_cfg.update(schema='independent512_perspective_visible_v1',
        visibility_rule='normal_camera dot (-point_camera)>1e-8',
        identity_prefix='mjp_confirmation512_v1',selected_variant=a.variant)
    dump(out/'config.json',generated_cfg);dump(out/'independence_checks.json',checks)
    report=(out/'REPORT.md').read_text(encoding='utf-8')
    report=report.replace('500帧','512帧')+'\n本集合仅用于冻结版本的一次性独立模拟确认，不用于调参。\n'
    (out/'REPORT.md').write_text(report,encoding='utf-8')
    dump(RUN/'p5/status.json',dict(state='DATA_GENERATED_GEOMETRY_AUDIT_PENDING',
        selected_variant=a.variant,input=str(out),checks=checks,solver_runs=0))
    print(json.dumps(checks),flush=True)
if __name__=='__main__': main()
