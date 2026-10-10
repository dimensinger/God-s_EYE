"""Re-score frozen poses after a renderer representation fix, without solving."""
import argparse
from dataclasses import replace
import json
from pathlib import Path
import cv2
import numpy as np
from core.metrics.facelet_geometry import build_facelet_geometry, render_facelet_regions
from .scene_generator import generate_scene
from .fast_adapter import FastResult
from .facelet_score import evaluate_result
from .statistics import write_json


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    records = [json.loads(x) for x in (args.source/'scenes.jsonl').read_text().splitlines()]
    old = [json.loads(x) for x in (args.source/'rows.jsonl').read_text().splitlines()]
    scenes = {}
    for r in records:
        s = generate_scene(r['scene_id'], r['seed'], width=r['width'], height=r['height'])
        # Assert generation did not alter frozen inputs; rebuild GT render only.
        np.testing.assert_array_equal(s.K, r['K'])
        np.testing.assert_array_equal(s.rvec_gt, r['rvec_gt'])
        np.testing.assert_array_equal(s.tvec_gt, r['tvec_gt'])
        np.testing.assert_array_equal(s.centers_xy, r['centers'])
        np.testing.assert_array_equal(s.corners_xy, r['corners'])
        assert list(s.physical_to_slot) == r['physical_to_slot']
        scenes[s.scene_id] = s
    rows = []
    with (args.output/'rows.jsonl').open('x', encoding='utf-8') as f:
        for index, r in enumerate(old):
            result = FastResult('fixed_template_cold', r['solve_success'], r['output'], r['solver'])
            score = evaluate_result(scenes[r['scene_id']], result)
            updated = {**r, 'score': score,
                'conservative_pass': bool(score['system_pass'] and not score['threshold_sensitive'])}
            rows.append(updated)
            f.write(json.dumps(updated, allow_nan=False)+'\n')
            f.flush()
            if index % 5 == 0:
                print(f'rescored {index+1}/{len(old)}', flush=True)
    main_rows = [r for r in rows if not r['diagnostic']]
    branch = {}
    for r in main_rows:
        b = r['solver']['branch']
        v = branch.setdefault(b, {'n': 0, 'pass': 0})
        v['n'] += 1
        v['pass'] += int(r['conservative_pass'])
    summary = {
        'source': str(args.source.resolve()), 'frozen_scene_input_equality': True,
        'pose_solver_rerun': False, 'scenes': len(main_rows),
        'clean_passed': sum(r['conservative_pass'] for r in main_rows),
        'branches': branch,
        'threshold_sensitive': sum(r['score']['threshold_sensitive'] for r in main_rows),
        'no_refined_candidate': sum(not r['solve_success'] for r in main_rows),
        'returned_but_iou_failed': sum(r['solve_success'] and not r['conservative_pass'] for r in main_rows),
        'fixed_backend_calls': sum(r['solver']['full_calls'] for r in rows),
        'algebraic_failures': sum(r['solver']['algebraic_failures'] for r in rows),
        'legacy_calls': 0,
        'diagnostic_passed': sum(r['conservative_pass'] for r in rows if r['diagnostic']),
        'solver_ms_p50_p95': np.quantile([r['solver']['elapsed_ms'] for r in main_rows],[.5,.95]).tolist(),
    }
    summary['clean_pass_rate'] = summary['clean_passed']/summary['scenes']
    summary['status'] = 'BLOCKED_CLEAN_GATE' if summary['clean_pass_rate'] < .8 else 'CLEAN_GATE_PASSED'
    write_json(args.output/'summary.json', summary)
    print(json.dumps(summary), flush=True)


if __name__ == '__main__':
    main()
