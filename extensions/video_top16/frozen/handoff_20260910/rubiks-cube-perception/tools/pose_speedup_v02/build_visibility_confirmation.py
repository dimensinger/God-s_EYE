"""One fresh512 after C9 freeze; seed/pose/input duplicates are checked, never redrawn."""
import os
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[key] = '1'
import contextlib, hashlib, json, sys, traceback
from pathlib import Path
from tools.pose_speedup_v01.common import ROOT, load, dump
from .run_visibility_prepared import OUT
DATA = OUT/'final_confirmation512'
GEOMETRY_SEED = 202609250001
ERROR_SEED = 202709250017
POSE_FIELDS = ('K','rvec_gt','tvec_gt','axis','theta1_deg','theta2_deg')


def pose_key(scene):
    return json.dumps({k:scene[k] for k in POSE_FIELDS},sort_keys=True,separators=(',',':'))


def observation_key(record):
    return json.dumps({k:v for k,v in record.items() if k!='frame_key'},
                      sort_keys=True,separators=(',',':'))


def main():
    frozen = json.loads((OUT/'final_candidate.json').read_text())
    for path,digest in frozen['sources'].items():
        if hashlib.sha256(Path(path).read_bytes()).hexdigest()!=digest:
            raise RuntimeError('Frozen implementation changed: '+path)
    if DATA.exists():
        raise FileExistsError('Fresh confirmation already attempted; never redraw it')
    seen_seeds=set(); seen_poses=set(); seen_observations=set(); inventory=[]; unknown=[]
    for path in sorted((ROOT/'artifacts').rglob('hidden_gt.jsonl')):
        records=load(path); recognized=0
        for row in records:
            scene=row.get('scene',row)
            if 'seed' not in scene or not all(k in scene for k in POSE_FIELDS):
                unknown.append(dict(path=str(path),frame_key=row.get('frame_key')))
                continue
            seen_seeds.add(int(scene['seed'])); seen_poses.add(pose_key(scene)); recognized+=1
        observation_path=path.with_name('observations.jsonl')
        if observation_path.exists():
            seen_observations.update(observation_key(r) for r in load(observation_path))
        inventory.append(dict(path=str(path),rows=len(records),recognized=recognized,
            digest=hashlib.sha256(path.read_bytes()).hexdigest()))
    reservation=dict(count=512,geometry_seed=GEOMETRY_SEED,error_seed=ERROR_SEED,
        geometry_seed_last=GEOMETRY_SEED+511,known_unique_seeds=len(seen_seeds),
        overlap=sorted(set(range(GEOMETRY_SEED,GEOMETRY_SEED+512)) & seen_seeds),
        inspected_files=inventory,unrecognized_rows=unknown,
        scope='Known on-disk simulation hidden_gt files below this repository artifacts directory')
    dump(OUT/'independent_seed_reservation.json',reservation)
    if unknown or reservation['overlap'] or not seen_seeds:
        raise RuntimeError('Historical-input audit is incomplete or seeds overlap; no data generated')
    DATA.mkdir()
    dump(DATA/'generation_attempt.json',dict(state='STARTED',geometry_seed=GEOMETRY_SEED,
        error_seed=ERROR_SEED,count=512,redraw_permitted=False))
    from tools.pose_joint_error import generate_realistic_joint_error_500 as gen
    from tools.pose_mixed_joint import perspective_generator
    dependencies=[Path(gen.__file__),Path(perspective_generator.__file__),
                  gen.REAL_BANK,gen.OLD_SPATIAL,gen.OLD_PER_CUBE]
    inputs={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in dependencies}
    dump(DATA/'generator_manifest.json',dict(inputs=inputs,frozen_candidate=str(OUT/'final_candidate.json')))
    original_argv=sys.argv[:]
    try:
        sys.argv=[gen.__file__,'--count','512','--geometry-seed',str(GEOMETRY_SEED),
                  '--error-seed',str(ERROR_SEED),'--out',str(DATA)]
        with (DATA/'generation.log').open('w',encoding='utf-8') as log:
            with contextlib.redirect_stdout(log),perspective_generator.corrected_generator_visibility():
                gen.main()
    except Exception:
        dump(DATA/'generation_failure.json',dict(error=traceback.format_exc(),redraw_permitted=False))
        raise
    finally:
        sys.argv=original_argv
    observations=load(DATA/'observations.jsonl'); truth=load(DATA/'hidden_gt.jsonl')
    lineage=load(DATA/'error_lineage.jsonl')
    if not len(observations)==len(truth)==len(lineage)==512:
        raise RuntimeError('Incomplete generated inputs; preserve the attempted set')
    for index,(obs,gt,entry) in enumerate(zip(observations,truth,lineage)):
        if not obs['frame_key']==gt['frame_key']==entry['frame_key']:
            raise RuntimeError('Generated identities do not align')
        obs['frame_key']=gt['frame_key']=entry['frame_key']='c7_final512:%04d'%index
    for name,rows in (('observations',observations),('hidden_gt',truth),('error_lineage',lineage)):
        gen.write_jsonl(DATA/(name+'.jsonl'),rows)
    seeds=[int(r['scene']['seed']) for r in truth]
    poses={pose_key(r['scene']) for r in truth}
    observation_signatures={observation_key(r) for r in observations}
    serialized=json.dumps(observations)
    forbidden=('rvec_gt','tvec_gt','source_frame_id','physical_to_slot')
    from tools.pose_mixed_joint.geometry_audit import main as audit_geometry
    audit_geometry(DATA,DATA/'input_audit')
    geometry=json.loads((DATA/'input_audit/geometry_summary.json').read_text())
    checks=dict(frames=512,unique_frame_keys=len({r['frame_key'] for r in observations}),
        seed_sequence_correct=seeds==list(range(GEOMETRY_SEED,GEOMETRY_SEED+512)),
        unique_seeds=len(set(seeds)),seed_overlap=len(set(seeds)&seen_seeds),
        unique_poses=len(poses),exact_pose_overlap=len(poses&seen_poses),
        unique_observations=len(observation_signatures),
        exact_observation_overlap=len(observation_signatures&seen_observations),
        inputs_unchanged=all(hashlib.sha256(Path(p).read_bytes()).hexdigest()==h for p,h in inputs.items()),
        observation_has_no_hidden_fields=not any(key in serialized for key in forbidden),
        visibility_conflicts=geometry['conflict_points'],max_projection_error_px=geometry['max_projection_error_px'],
        historical_scope=reservation['scope'],redraw_permitted=False)
    checks['passed']=(checks['unique_frame_keys']==checks['unique_seeds']==checks['unique_poses']==checks['unique_observations']==512
        and checks['seed_sequence_correct'] and checks['inputs_unchanged']
        and not checks['seed_overlap'] and not checks['exact_pose_overlap'] and not checks['exact_observation_overlap']
        and checks['observation_has_no_hidden_fields'] and not checks['visibility_conflicts']
        and checks['max_projection_error_px']<1e-6)
    dump(DATA/'independence_checks.json',checks)
    config=json.loads((DATA/'config.json').read_text())
    config.update(schema='v02_c7_fresh512_perspective_visible',identity_prefix='c7_final512',
                  selected_variant=frozen['variant'],default_replaced=False)
    dump(DATA/'config.json',config)
    report=(DATA/'REPORT.md').read_text(encoding='utf-8').replace('500帧','512帧')
    report+='\n本集合在C9实现冻结后一次性生成，使用同一真实误差库的新抽样；不等于新真实视频验证，不因结果而重抽。\n'
    (DATA/'REPORT.md').write_text(report,encoding='utf-8')
    dump(DATA/'status.json',dict(state='INPUTS_READY' if checks['passed'] else 'INPUT_AUDIT_FAILED',
         solver_runs=0,independence_checks=checks,default_replaced=False))
    print(json.dumps(checks),flush=True)
    if not checks['passed']:
        raise RuntimeError('Generated confirmation failed input checks; no redraw permitted')


if __name__ == '__main__':
    main()
