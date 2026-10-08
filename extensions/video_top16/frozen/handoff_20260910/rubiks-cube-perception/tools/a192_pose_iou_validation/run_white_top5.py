"""Retest frozen scenes under Top-5, identity-free white-facelet acceptance."""
import argparse
from dataclasses import asdict
import json
from pathlib import Path
from contextlib import ExitStack
from unittest.mock import patch
import numpy as np
from core.pose.algebraic_adapter import preload_canonical_solver
from .scene_generator import generate_scene
from .inject_errors import inject
from .error_bank import build_error_bank, audit_error_bank_replay
from .white_top5 import solve_top5, prepare_gt, score_pose
from .statistics import write_json

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    source = ROOT/'artifacts/a192_pose_iou_validation_v1/fast_cold_gate/run001'
    frozen = [json.loads(x) for x in (source/'scenes.jsonl').read_text().splitlines()]
    historical = {r['scene_id']:r for r in map(json.loads,(source/'rows.jsonl').read_text().splitlines()) if not r['diagnostic']}
    manifest = ROOT/'external/evaluation_dev_full412/evaluation_manifest.jsonl'
    cache = ROOT/'artifacts/a192_gated_fallback_v1/cache/full412_a192_run001/rows.jsonl'
    donors = build_error_bank(cache,manifest)
    provenance = preload_canonical_solver(native=True)
    write_json(args.output/'preflight.json', {'source':str(source), 'scene_count':len(frozen),
        'backend':asdict(provenance), 'error_bank_replay':audit_error_bank_replay(donors,cache),
        'conditions':['C0_clean','C3_joint'], 'repeats':1,
        'ranking':'full observation cost, geometrically distinct states, maximum5, NO GT',
        'retention':'keep5 instead of2, refinement cap remains2; unrefined physical seeds are valid candidates',
        'matching':'one-to-one predicted/GT blocks ignoring physical IDs; every eval block strictly IoU>.75',
        'grazing':'GT only >=80 degrees exempt; one complete pose must pass, no cross-pose assembly',
        'time_budget':'unchanged150ms soft cold-start; this is not a validated10ms frontend',
        'evidence_scope':'40 scene diagnostic, centers retain oracle identity and center FP optimism; no RGB/tracking',
    })
    # Freeze the identical source manifest verbatim before any new solve.
    (args.output/'scenes.jsonl').write_bytes((source/'scenes.jsonl').read_bytes())
    rows = []
    with ExitStack() as stack, (args.output/'rows.jsonl').open('x',encoding='utf-8') as f:
        targets = ['core.modules.geometry_pnp.solve_pose_v1','core.modules.geometry_pnp_color.solve_pose_color_aware',
            'tools.a192_pose_iou_validation.solver_adapter.solve_pose_v1',
            'tools.a192_pose_iou_validation.solver_adapter.solve_pose_color_aware']
        guards = [stack.enter_context(patch(t,side_effect=AssertionError('legacy solver forbidden'))) for t in targets]
        for r in frozen:
            s = generate_scene(r['scene_id'],r['seed'],width=r['width'],height=r['height'])
            for actual, expected in [(s.K,r['K']),(s.rvec_gt,r['rvec_gt']),(s.tvec_gt,r['tvec_gt']),
                                     (s.centers_xy,r['centers']),(s.corners_xy,r['corners'])]:
                np.testing.assert_array_equal(actual,expected)
            gt = prepare_gt(s)
            old = historical[s.scene_id]
            oldscore = score_pose(s,old['output'],gt) if old['solve_success'] else None
            for condition in ('C0_clean','C3_joint'):
                obs = inject(s,condition,donors,seed=s.seed*1009+4)
                candidates,diagnostics = solve_top5(obs,s)
                # Freeze ranked outputs before GT scoring. No sort/filter by IoU.
                for candidate in candidates:
                    candidate['white_score'] = score_pose(s,candidate['output'],gt)
                passing = [c['rank'] for c in candidates if c['white_score']['conservative_pass']]
                row = {'scene_id':s.scene_id, 'condition':condition,
                    'top1_pass':1 in passing, 'top5_pass':bool(passing), 'passing_ranks':passing,
                    'candidates':candidates,'solver':diagnostics,'donor_ids':obs.donor_ids,
                    'center_fn':obs.center_false_negative_count,'vertex_fn':obs.vertex_false_negative_count,
                    'center_fp':obs.center_false_positive_count,'vertex_fp':obs.vertex_false_positive_count,
                    'historical_top1_white_score':oldscore if condition=='C0_clean' else None}
                rows.append(row)
                f.write(json.dumps(row,allow_nan=False)+'\n')
                f.flush()
                print(json.dumps({'scene':s.scene_id,'condition':condition,'n':len(candidates),
                    'top1':row['top1_pass'],'top5':row['top5_pass'],
                    'calls':diagnostics['full_calls']}),flush=True)
        assert all(g.call_count==0 for g in guards)
    summary = {}
    for condition in ('C0_clean','C3_joint'):
        group = [r for r in rows if r['condition']==condition]
        summary[condition] = {'n':len(group),'top1_pass':sum(r['top1_pass'] for r in group),
            'top5_pass':sum(r['top5_pass'] for r in group),
            'no_candidates':sum(not r['candidates'] for r in group),
            'returned_but_no_pass':sum(bool(r['candidates']) and not r['top5_pass'] for r in group),
            'candidate_count_histogram':{str(n):sum(len(r['candidates'])==n for r in group) for n in range(6)},
            'solve_ms_p50_p95':np.quantile([r['solver']['elapsed_ms_with_top5'] for r in group],[.5,.95]).tolist(),
            'full_calls':sum(r['solver']['full_calls'] for r in group),
            'algebraic_failures':sum(r['solver']['algebraic_failures'] for r in group),
            'raw_native_top5_pass':sum(any(c['white_score']['pass'] for c in r['candidates']) for r in group)}
    clean = [r for r in rows if r['condition']=='C0_clean']
    summary['historical_same_top1_white_pass'] = sum(bool(r['historical_top1_white_score'] and r['historical_top1_white_score']['conservative_pass']) for r in clean)
    clean_ids = {r['scene_id'] for r in clean if r['top5_pass']}
    summary['joint_on_clean_top5_solvable'] = {'n':len(clean_ids),
        'pass':sum(r['top5_pass'] for r in rows if r['condition']=='C3_joint' and r['scene_id'] in clean_ids)}
    summary['legacy_calls'] = 0
    write_json(args.output/'summary.json',summary)
    print(json.dumps(summary),flush=True)


if __name__ == '__main__':
    main()
