"""Freeze verified C7 as C9, draw one new set, and audit its independence."""
import os
for key in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[key] = '1'
os.environ['MPLBACKEND'] = 'Agg'
import contextlib
import json
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path
from .final_confirmation_common import *
from .run_visibility_prepared import OUT as C7, NAME
POSE_KEYS = ('K', 'rvec_gt', 'tvec_gt', 'axis', 'theta1_deg', 'theta2_deg')


def encoded(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False)


def pose_signature(scene):
    return encoded({k:scene[k] for k in POSE_KEYS}) if all(k in scene for k in POSE_KEYS) else None


def observation_signature(row):
    keys = ('K', 'image_size', 'vertices_xy', 'centers_xy')
    if not all(k in row for k in keys):
        return None
    value = {k:row[k] for k in keys}
    for key in ('vertices_xy', 'centers_xy'):
        value[key] = sorted(value[key])
    value['rois'] = sorted([{
        'box_xyxy':roi.get('box_xyxy'), 'roi':roi.get('roi'),
        'points':{kind:sorted(points, key=encoded) for kind, points in roi.get('points', {}).items()}
        } for roi in row.get('observed_rois', [])], key=encoded)
    return encoded(value)


def historical_inventory():
    paths = []
    for directory, subdirs, files in os.walk(ROOT.parents[1]):
        subdirs[:] = [x for x in subdirs if x not in ('.venv', '.git', 'node_modules', '__pycache__', 'frozen_source_snapshot')]
        if Path(directory).is_relative_to(OUT):
            subdirs[:] = []
            continue
        paths.extend(Path(directory) / name for name in files if name.endswith('.jsonl') and (
            'hidden_gt' in name or 'observations' in name or name == 'scenes.jsonl'))
    inventory = []; seeds = set(); poses = set(); observations = set(); errors = set()
    for path in sorted(paths):
        count = recognized = 0
        for row in load(path):
            count += 1
            scene = row.get('scene', row)
            if isinstance(scene, dict) and 'seed' in scene:
                seeds.add(int(scene['seed'])); recognized += 1
            pose = pose_signature(scene)
            if pose is not None:
                poses.add(pose)
            observation = observation_signature(row)
            if observation is not None:
                observations.add(observation)
        config_path = path.parent / 'config.json'
        if config_path.exists():
            config = read_json(config_path)
            if isinstance(config, dict) and isinstance(config.get('error_seed'), int):
                errors.add(config['error_seed'])
        inventory.append(dict(path=str(path), digest=digest(path), rows=count, recognized_seeds=recognized))
    return inventory, seeds, poses, observations, errors


def freeze(inventory, seeds, errors):
    if FREEZE.exists():
        frozen = read_json(FREEZE); verify(frozen['source_versions']); verify(frozen['empirical_inputs'])
        return frozen
    if set(range(GEOMETRY_SEED, GEOMETRY_SEED + COUNT)) & seeds or ERROR_SEED in errors:
        raise RuntimeError('Proposed seed has already been used; no data drawn')
    for scope in ('development', 'known512'):
        if not read_json(C7 / scope / 'summary.json')['passed']:
            raise RuntimeError('C7 regression incomplete')
    if not read_json(C7 / 'timing500/output_audit.json')['passed']:
        raise RuntimeError('Full timing outputs not audited')
    previous = read_json(C7 / 'timing500/config.json')
    versions = dict(previous['sources']); verify(versions)
    names = ('final_confirmation_common.py', 'prepare_final_confirmation.py', 'run_final_confirmation.py',
             'coverage_tolerance.py', 'assess_saved.py')
    paths = [Path(__file__).with_name(n) for n in names]
    paths += [ROOT / p for p in (
        'tools/pose_speedup_v01/result_journal.py',
        'tools/pose_mixed_joint/judge_cache.py', 'tools/pose_mixed_joint/confirmation_shared_eval.py',
        'tools/pose_mixed_joint/perspective_generator.py', 'tools/pose_mixed_joint/geometry_audit.py',
        'tools/pose_joint_error/reevaluate_four_conditions.py', 'tools/pose_joint_error/build_p2_simulation.py',
        'tools/top64_uniform_error/generator_adapter.py', 'tools/top64_uniform_error/recall_v2/iou_layer.py')]
    versions.update({str(p):digest(p) for p in paths})
    from tools.pose_joint_error import generate_realistic_joint_error_500 as generator
    empirical = {str(p):digest(p) for p in (generator.REAL_BANK, generator.OLD_SPATIAL, generator.OLD_PER_CUBE)}
    stable = read_json(ROOT / 'artifacts/pose_speedup_v01/20260924_run001/s0/stable_reference.json')
    OUT.mkdir(parents=True, exist_ok=True)
    snapshot = OUT / 'frozen_source_snapshot'
    for path in versions:
        source = Path(path); target = snapshot / source.relative_to(ROOT.parents[1])
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)
        if digest(target) != versions[path]:
            raise RuntimeError('Source snapshot differs')
    frozen = dict(state='FROZEN_BEFORE_DRAW', frozen_utc=datetime.now(timezone.utc).isoformat(),
        variant='C9_frozen_C7', implementation=NAME, entry='tools.pose_speedup_v02.run_visibility_prepared.predict',
        reference='R_work', legacy_config=stable['legacy_config'], source_versions=versions,
        empirical_inputs=empirical, history_inventory=inventory, geometry_seed=GEOMETRY_SEED,
        error_seed=ERROR_SEED, count=COUNT, default_replaced=False, parameter_tuning_permitted=False,
        acceptance=dict(strict_top16_minimum=385, coverage_threshold=.5, max_drop=.10,
                        fixed_reference='R_work', top1_independent=True, unknown_reference_not_success=True),
        caveat='Fresh simulated scenes and error draws conditional on the unchanged empirical bank; not unseen real video validation')
    dump(FREEZE, frozen)
    return frozen


def generate(frozen):
    completed = OUT / 'generation_complete.json'
    if completed.exists():
        verify(read_json(completed)['data_versions'])
        return
    attempted = OUT / 'generation_started.json'
    if attempted.exists() or DATA.exists():
        raise RuntimeError('Prior incomplete draw retained. Review it; do not redraw')
    dump(attempted, dict(geometry_seed=GEOMETRY_SEED, error_seed=ERROR_SEED, count=COUNT,
                         utc=datetime.now(timezone.utc).isoformat(), freeze_digest=digest(FREEZE)))
    from tools.pose_joint_error import generate_realistic_joint_error_500 as generator
    from tools.pose_mixed_joint.perspective_generator import corrected_generator_visibility
    previous = sys.argv[:]
    try:
        sys.argv = [generator.__file__, '--count', str(COUNT), '--geometry-seed', str(GEOMETRY_SEED),
                    '--error-seed', str(ERROR_SEED), '--out', str(DATA)]
        with (OUT / 'generation.log').open('w', encoding='utf-8') as log:
            with contextlib.redirect_stdout(log), corrected_generator_visibility():
                generator.main()
    finally:
        sys.argv = previous
    groups = {n:load(DATA / (n + '.jsonl')) for n in ('observations', 'hidden_gt', 'error_lineage')}
    if any(len(rows) != COUNT for rows in groups.values()):
        raise RuntimeError('Incomplete draw; do not redraw')
    for index in range(COUNT):
        if len({rows[index]['frame_key'] for rows in groups.values()}) != 1:
            raise RuntimeError('Generated row identity mismatch')
        for rows in groups.values():
            rows[index]['frame_key'] = '%s:%04d' % (PREFIX, index)
    for name, rows in groups.items():
        generator.write_jsonl(DATA / (name + '.jsonl'), rows)
    config = read_json(DATA / 'config.json')
    config.update(identity_prefix=PREFIX, frozen_variant='C9_frozen_C7',
                  visibility_rule='normal_camera dot (-point_camera)>1e-8', independent_confirmation=True)
    dump(DATA / 'config.json', config)
    verify(frozen['source_versions']); verify(frozen['empirical_inputs'])
    versions = {str(DATA / (name + '.jsonl')):digest(DATA / (name + '.jsonl')) for name in groups}
    versions[str(DATA / 'config.json')] = digest(DATA / 'config.json')
    dump(completed, dict(data_versions=versions, count=COUNT, redraws=0))


def audit_inputs(frozen, known_seeds, known_poses, known_observations):
    import cv2
    import numpy as np
    from tools.pose_mixed_joint.geometry_audit import main as audit_geometry
    cv2.setNumThreads(1)
    obs = load(DATA / 'observations.jsonl'); truth = load(DATA / 'hidden_gt.jsonl')
    seeds = [int(row['scene']['seed']) for row in truth]
    poses = [pose_signature(row['scene']) for row in truth]
    observations = [observation_signature(row) for row in obs]
    expected = ['%s:%04d' % (PREFIX, i) for i in range(COUNT)]
    geometry_dir = DATA / 'geometry_audit'
    audit_geometry(DATA, geometry_dir)
    geometry = read_json(geometry_dir / 'geometry_summary.json')
    data_versions = read_json(OUT / 'generation_complete.json')['data_versions']
    checks = dict(frames=len(obs), unique_frame_keys=len({r['frame_key'] for r in obs}),
        keys_in_order=[r['frame_key'] for r in obs] == expected == [r['frame_key'] for r in truth],
        geometry_seed_sequence=seeds == list(range(GEOMETRY_SEED, GEOMETRY_SEED + COUNT)),
        seed_overlap=len(set(seeds) & known_seeds), exact_pose_overlap=len(set(poses) & known_poses),
        exact_observation_overlap=len(set(observations) & known_observations),
        unique_poses=len(set(poses)), unique_observations=len(set(observations)),
        known_unique_seeds=len(known_seeds), known_unique_poses=len(known_poses),
        known_unique_observations=len(known_observations),
        single_roi=all(len(r.get('observed_rois', [])) == 1 for r in obs),
        finite_points=all(np.isfinite(np.asarray(r[k], float)).all() for r in obs for k in ('vertices_xy', 'centers_xy', 'K')),
        zero_observation_frames=sum(not r['vertices_xy'] and not r['centers_xy'] for r in obs),
        low_point_or_no_center_frames=sum(len(r['vertices_xy']) < 4 or not r['centers_xy'] for r in obs),
        no_truth_in_observations=not any(word in encoded(obs) for word in ('rvec_gt', 'tvec_gt', 'source_frame_id', 'physical_to_slot')),
        geometry=geometry, data_versions=data_versions, freeze_digest=digest(FREEZE), redraws=0)
    checks['passed'] = (checks['frames'] == checks['unique_frame_keys'] == COUNT and
        checks['keys_in_order'] and checks['geometry_seed_sequence'] and
        checks['seed_overlap'] == checks['exact_pose_overlap'] == checks['exact_observation_overlap'] == 0 and
        checks['unique_poses'] == checks['unique_observations'] == COUNT and
        checks['single_roi'] and checks['finite_points'] and checks['no_truth_in_observations'] and
        geometry['conflict_points'] == 0 and geometry['max_projection_error_px'] < 1e-6)
    verify(frozen['source_versions']); verify(frozen['empirical_inputs']); verify(data_versions)
    dump(DATA / 'input_audit.json', checks)
    print(json.dumps({k:v for k,v in checks.items() if k != 'data_versions'}), flush=True)
    if not checks['passed']:
        raise RuntimeError('Input audit failed; keep this draw and do not run confirmation')


def main():
    inventory, seeds, poses, observations, errors = historical_inventory()
    print(json.dumps(dict(state='HISTORY_INSPECTED', files=len(inventory),
        seeds=len(seeds), poses=len(poses), observations=len(observations))), flush=True)
    frozen = freeze(inventory, seeds, errors)
    verify({row['path']:row['digest'] for row in frozen['history_inventory']})
    print(json.dumps(dict(state='FROZEN', source_files=len(frozen['source_versions']),
        geometry_seed=GEOMETRY_SEED, error_seed=ERROR_SEED, count=COUNT)), flush=True)
    generate(frozen)
    if (DATA / 'input_audit.json').exists():
        prior = read_json(DATA / 'input_audit.json'); verify(prior['data_versions'])
        if not prior['passed']:
            raise RuntimeError('Prior input audit failed; no new draw allowed')
        print(json.dumps(dict(state='EXISTING_INPUT_AUDIT_REUSED', frames=COUNT)), flush=True)
    else:
        audit_inputs(frozen, seeds, poses, observations)


if __name__ == '__main__':
    main()
