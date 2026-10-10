"""Freeze and audit the fast chain's clean gate before causal A192 claims."""
import argparse
from dataclasses import asdict
import json
from pathlib import Path
from unittest.mock import patch
import numpy as np
from core.pose.algebraic_adapter import preload_canonical_solver
from tools.a192_pose_iou_validation.error_bank import build_error_bank, audit_error_bank_replay
from tools.a192_pose_iou_validation.scene_generator import generate_scene
from tools.a192_pose_iou_validation.inject_errors import inject
from tools.a192_pose_iou_validation.fast_adapter import solve_fast
from tools.a192_pose_iou_validation.facelet_score import evaluate_result
from tools.a192_pose_iou_validation.statistics import write_json

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--scenes', type=int, default=40)
    args = parser.parse_args()
    if args.output.exists():
        raise SystemExit('Refusing to overwrite an existing audit')
    args.output.mkdir(parents=True)
    manifest = ROOT / 'external/evaluation_dev_full412/evaluation_manifest.jsonl'
    cache = ROOT / 'artifacts/a192_gated_fallback_v1/cache/full412_a192_run001/rows.jsonl'
    donors = build_error_bank(cache, manifest)
    provenance = preload_canonical_solver(native=True)
    records = [json.loads(x) for x in manifest.read_text(encoding='utf-8').splitlines()]
    sizes = [(r['image_width'], r['image_height']) for r in records]
    scenes = []
    for i in range(args.scenes):
        seed = 20260913 + i * 100003
        width, height = sizes[int(np.random.default_rng(seed ^ 0x51A7E).integers(len(sizes)))]
        scene = generate_scene(i, seed, width=width, height=height)
        scenes.append(scene)
    write_json(args.output / 'preflight.json', {
        'backend': asdict(provenance), 'replay': audit_error_bank_replay(donors, cache),
        'seed': 20260913, 'scene_count': args.scenes,
        'clean_gate': 0.8, 'iou_threshold_strict': 0.75, 'gt_grazing_degrees': 80,
        'main': 'current cold-start defaults, 150ms soft frame budget, max128 roots, max2 refinements',
        'diagnostic': 'first 4 frozen scenes, same work caps with time cutoffs disabled; not speed evidence',
        'selection': 'lowest full-observation cost refined candidate; no calibrated online acceptance claim',
    })
    with (args.output / 'scenes.jsonl').open('x', encoding='utf-8') as handle:
        for s in scenes:
            payload = {'scene_id': s.scene_id, 'seed': s.seed, 'width': s.width, 'height': s.height,
                'K': s.K.tolist(), 'rvec_gt': s.rvec_gt.tolist(), 'tvec_gt': s.tvec_gt.tolist(),
                'axis': s.axis, 'theta1': s.theta1_deg, 'theta2': s.theta2_deg,
                'bbox': s.cube_bbox, 'moves': s.moves, 'physical_to_slot': s.physical_to_slot,
                'centers': s.centers_xy.tolist(), 'corners': s.corners_xy.tolist(),
                'visible_centers': s.gt_visible_center_mask.tolist(),
                'visible_corners': s.gt_visible_corner_mask.tolist()}
            handle.write(json.dumps(payload) + '\n')
    rows = []
    # Guard both direct and adapter-bound legacy entry points during every run.
    targets = ['core.modules.geometry_pnp.solve_pose_v1',
               'core.modules.geometry_pnp_color.solve_pose_color_aware',
               'tools.a192_pose_iou_validation.solver_adapter.solve_pose_v1',
               'tools.a192_pose_iou_validation.solver_adapter.solve_pose_color_aware']
    from contextlib import ExitStack
    with ExitStack() as stack, (args.output / 'rows.jsonl').open('x', encoding='utf-8') as handle:
        guards = [stack.enter_context(patch(t, side_effect=AssertionError('legacy solver forbidden'))) for t in targets]
        for diagnostic, subset in ((False, scenes), (True, scenes[:4])):
            for scene in subset:
                obs = inject(scene, 'C0_clean', donors, scene.seed)
                result = solve_fast(obs, scene.K, scene.cube_bbox, scene.width, scene.height,
                                    count_only=diagnostic)
                score = evaluate_result(scene, result)
                row = {'scene_id': scene.scene_id, 'condition': 'C0_clean',
                       'diagnostic': diagnostic, 'solve_success': result.success,
                       'conservative_pass': bool(score['system_pass'] and not score['threshold_sensitive']),
                       'score': score, 'solver': result.diagnostics,
                       'output': {k: v.tolist() if hasattr(v, 'tolist') else v for k, v in result.output.items()}}
                rows.append(row)
                handle.write(json.dumps(row, allow_nan=False) + '\n')
                handle.flush()
                print(json.dumps({'scene': scene.scene_id, 'diagnostic': diagnostic,
                    'pass': row['conservative_pass'], **result.diagnostics}), flush=True)
        assert all(g.call_count == 0 for g in guards)
    main_rows = [r for r in rows if not r['diagnostic']]
    passed = sum(r['conservative_pass'] for r in main_rows)
    calls = sum(r['solver']['full_calls'] for r in rows)
    summary = {'scenes': len(main_rows), 'clean_passed': passed,
        'clean_pass_rate': passed / len(main_rows), 'legacy_calls': 0,
        'fixed_backend_calls': calls,
        'solver_ms_p50_p95': np.quantile([r['solver']['elapsed_ms'] for r in main_rows], [.5,.95]).tolist(),
        'diagnostic_clean_passed': sum(r['conservative_pass'] for r in rows if r['diagnostic']),
        'status': 'BLOCKED_CLEAN_GATE' if passed / len(main_rows) < .8 else 'CLEAN_GATE_PASSED'}
    write_json(args.output / 'summary.json', summary)
    text = '# Fast pose chain clean gate\n\n' + json.dumps(summary, indent=2) + '\n\n'
    text += ('Clean gate is below the frozen 80% requirement. A192 causal/formal runs are stopped. '
             'This is cold-start top1 proposal geometry, not steady-state tracking or calibrated acceptance. '
             'No legacy solver was called. Fixed-template kernel performance alone does not establish '
             'unknown-correspondence cold-start coverage.\n')
    (args.output / 'report.md').write_text(text, encoding='utf-8')
    if summary['status'].startswith('BLOCKED'):
        (args.output / 'BLOCKED.md').write_text(text, encoding='utf-8')
    print(json.dumps(summary), flush=True)


if __name__ == '__main__':
    main()
