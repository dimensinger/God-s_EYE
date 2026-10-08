"""Freeze the accepted development variant before drawing its only confirmation set."""
import contextlib,hashlib,json,shutil,sys
from pathlib import Path
from datetime import datetime,timezone
from .common import ROOT,RUN,load,dump,status
from .perspective_generator import corrected_generator_visibility

def signature(scene):
    keys=('K','rvec_gt','tvec_gt','axis','theta1_deg','theta2_deg')
    return json.dumps({k:scene[k] for k in keys},sort_keys=True)

def main():
    selected=RUN/'p4/full500_balanced_order_v1'
    result=json.loads((selected/'summary.json').read_text())
    assert result['development_accuracy_pass'] and result['frames']==500 and not result['errors']
    assert not result['baseline_losses']
    assert json.loads((selected/'observation_audit.json').read_text())['passed']
    assert json.loads((RUN/'p4/experimental_entry_parity.json').read_text())['passed']
    assert json.loads((RUN/'p4/continuation_integrity.json').read_text())['original_sources_unchanged']
    reservation=json.loads((RUN/'p5/seed_reservation.json').read_text())
    assert reservation['proposed_overlap_with_known_scenes']==0
    out=RUN/'p5/confirmation512_v1';freeze=RUN/'p5/frozen_balanced_solver.json'
    if out.exists() or freeze.exists(): raise FileExistsError('Do not redraw or overwrite frozen confirmation')
    from . import experimental_inference
    from .geometry_adapter import geometry
    geometry()
    names=('experimental_inference','online_supplement','balanced_task_order','plateau_retention',
        'bounded_generation','portfolio','portfolio_cache','mixed_initializers','mixed_refine',
        'vertex_only','geometry_adapter','candidate_helpers','perspective_generator')
    source_paths={ROOT/'tools/pose_mixed_joint'/(n+'.py') for n in names}
    external=ROOT.parents[1]/'external_review/d4_20260913/GodsEye_unknown_correspondence_D4_20260913'
    for module in list(sys.modules.values()):
        value=getattr(module,'__file__',None)
        if not value: continue
        path=Path(value).resolve()
        if path.suffix=='.py' and (path.is_relative_to(ROOT) or path.is_relative_to(external)):
            if '.venv' not in str(path) and 'freeze_balanced_confirmation' not in path.name:
                source_paths.add(path)
    source_paths.add(ROOT/'tools/pose_joint_error/generate_realistic_joint_error_500.py')
    source_paths.add(ROOT/'test/positionSolve/native/cube_polish.dll')
    versions={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(source_paths)}
    snapshot=RUN/'p5/frozen_source_snapshot';snapshot.mkdir(parents=True,exist_ok=False)
    for path in sorted(source_paths):
        relative=Path('project')/path.relative_to(ROOT) if path.is_relative_to(ROOT) else Path('external')/path.relative_to(external)
        target=snapshot/relative;target.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(path,target)
    cfg=json.loads((RUN/'p0/baseline_config.json').read_text())
    frozen=dict(state='FROZEN_BEFORE_GENERATION',variant='MJP_R1_evidence_balanced',
        frozen_utc=datetime.now(timezone.utc).isoformat(),legacy_config=cfg,source_versions=versions,
        development_result=str(selected),development_hits=result['hits'],seed_reservation=reservation,
        runtime_entry='tools.pose_mixed_joint.experimental_inference.solve_frame',
        acceptance_contract=json.loads((RUN/'p0/acceptance_contract.json').read_text()),
        empty_input_policy='retain frame; zero observations produce no candidate for both methods',
        parameter_tuning_after_generation=False,default_replaced=False,
        caveat='Independent geometry/error draws conditional on the existing empirical bank, not unseen real videos')
    dump(freeze,frozen)
    status('p5','FROZEN_GENERATING_CONFIRMATION',selected_variant=frozen['variant'],output=str(out),solver_runs=0)
    from tools.pose_joint_error import generate_realistic_joint_error_500 as generator
    previous=sys.argv[:]
    try:
        sys.argv=[generator.__file__,'--count','512','--geometry-seed',str(reservation['geometry_seed']),
            '--error-seed',str(reservation['error_seed']),'--out',str(out)]
        with (RUN/'p5/generation_log.txt').open('w',encoding='utf-8') as log:
            with contextlib.redirect_stdout(log),corrected_generator_visibility(): generator.main()
    finally: sys.argv=previous
    observations=load(out/'observations.jsonl');truth=load(out/'hidden_gt.jsonl');lineage=load(out/'error_lineage.jsonl')
    assert len(observations)==len(truth)==len(lineage)==512
    for i,(o,g,e) in enumerate(zip(observations,truth,lineage)):
        assert o['frame_key']==g['frame_key']==e['frame_key']
        key='mjp_confirmation512_v1:%04d'%i
        o['frame_key']=g['frame_key']=e['frame_key']=key
    for name,rows in (('observations',observations),('hidden_gt',truth),('error_lineage',lineage)):
        generator.write_jsonl(out/(name+'.jsonl'),rows)
    known_seeds=set();known_poses=set()
    for item in reservation['inspected_files']:
        for row in load(Path(item['path'])):
            scene=row.get('scene',row)
            if 'seed' in scene: known_seeds.add(int(scene['seed']))
            if all(k in scene for k in ('K','rvec_gt','tvec_gt','axis','theta1_deg','theta2_deg')):
                known_poses.add(signature(scene))
    seeds={int(r['scene']['seed']) for r in truth};poses={signature(r['scene']) for r in truth}
    checks=dict(rows=len(observations),unique_frame_keys=len({o['frame_key'] for o in observations}),
        unique_geometry_seeds=len(seeds),seed_overlap=len(seeds & known_seeds),exact_pose_overlap=len(poses & known_poses))
    assert checks['unique_frame_keys']==checks['unique_geometry_seeds']==512
    assert checks['seed_overlap']==checks['exact_pose_overlap']==0
    serialized=json.dumps(observations)
    assert all(word not in serialized for word in ('rvec_gt','tvec_gt','source_frame_id','physical_to_slot'))
    for source,digest in versions.items():
        assert hashlib.sha256(Path(source).read_bytes()).hexdigest()==digest,'Source changed during generation'
    generated_cfg=json.loads((out/'config.json').read_text())
    generated_cfg.update(schema='independent512_perspective_visible_v1',
        visibility_rule='normal_camera dot (-point_camera)>1e-8',
        identity_prefix='mjp_confirmation512_v1',selected_variant=frozen['variant'])
    dump(out/'config.json',generated_cfg);dump(out/'independence_checks.json',checks)
    report=(out/'REPORT.md').read_text(encoding='utf-8').replace('500帧','512帧')
    report+='\n本集合在冻结MJP-R1版本后生成，仅用于一次性独立模拟确认，不用于调参。\n'
    (out/'REPORT.md').write_text(report,encoding='utf-8')
    status('p5','DATA_GENERATED_GEOMETRY_AUDIT_PENDING',input=str(out),checks=checks,
        selected_variant=frozen['variant'],solver_runs=0,default_replaced=False)
    print(json.dumps(checks),flush=True)
if __name__=='__main__': main()
