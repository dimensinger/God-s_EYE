"""复查验收集合，固化逐例IoU结果，并绘制GT与候选的facelet叠加图。"""
from __future__ import annotations

import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon, Patch
import numpy as np

from benchmark_cube_pnp_noisy_candidates import prepare_observation
from cube_pnp_noisy_candidates import refine
from facelet_overlap_criterion import FaceletOverlapCriterion, OverlapConfig, facelet_geometry


def plot_examples(rows, destination):
    full = [r for r in rows if r['regime'] == 'full']
    selected = [next(r for r in full if r['index'] == 120 and r['seed'] == 11 and r['rho'] == .002),
                next(r for r in full if r['index'] == 125 and r['seed'] == 11 and r['rho'] == .008),
                min((r for r in full if r['best']), key=lambda r: r['best']['min_iou'])]
    fig, axs = plt.subplots(2, 3, figsize=(16, 10), layout='constrained')
    for col, row in enumerate(selected):
        K = np.array(row['K'])
        gt = facelet_geometry(np.array(row['parameters_gt']), K)
        ids = np.array(row['criterion']['eligible_ids'])
        for ax, key in zip(axs[:, col], ('top1', 'best')):
            score = row[key]
            pred = facelet_geometry(np.array(row[key+'_parameters']), K)
            perm = np.array(score['permutation'])
            for i in np.flatnonzero(gt['facing'] > 0):
                ax.add_patch(Polygon(gt['polygons'][i], fill=False, edgecolor='#c2c6ca',
                                     linestyle='--', linewidth=.8))
            for j, i in enumerate(ids):
                color = '#078074' if score['ious'][j] > .7 else '#d96135'
                ax.add_patch(Polygon(pred['polygons'][perm[i]], facecolor=color,
                                     edgecolor=color, alpha=.22))
                ax.add_patch(Polygon(gt['polygons'][i], fill=False, edgecolor='#263443', linewidth=1.1))
            worst = ids[int(np.argmin(score['ious']))]
            center = gt['polygons'][worst].mean(axis=0)
            ax.text(*center, f'{min(score["ious"]):.2f}', ha='center', va='center',
                    fontsize=9, color='#9e2424', bbox=dict(facecolor='white', alpha=.8, edgecolor='none'))
            points = np.array(row['input_pixels'])
            ax.scatter(points[:,0], points[:,1], marker='x', c='#8f226c', s=25, zorder=5)
            bounds = gt['polygons'][gt['facing'] > 0].reshape(-1, 2)
            ax.set(xlim=(bounds[:,0].min()-20,bounds[:,0].max()+20),
                   ylim=(bounds[:,1].max()+20,bounds[:,1].min()-20), xlabel='image x / px', ylabel='image y / px')
            ax.set_aspect('equal')
            which = 'Minimum keypoint residual' if key == 'top1' else 'Best facelet IoU in set (oracle)'
            ax.set_title(f'{which}\ncase {row["index"]}, seed {row["seed"]}, rho {row["rho"]:g}; '
                         f'min IoU {score["min_iou"]:.3f} — {"PASS" if score["passed"] else "FAIL"}', fontsize=10)
    fig.legend(handles=[Patch(facecolor='#078074', alpha=.4, label='Candidate facelet: IoU > 0.70'),
                        Patch(facecolor='#d96135', alpha=.4, label='Candidate facelet: IoU <= 0.70'),
                        Patch(fill=False, edgecolor='#263443', label='Eligible GT facelet'),
                        Patch(fill=False, edgecolor='#c2c6ca', linestyle='--', label='Excluded GT facelet')],
               loc='outside lower center', ncol=4, fontsize=9)
    fig.suptitle('Every eligible facelet must exceed 0.70 IoU; no axis-error penalty', fontsize=15)
    fig.savefig(destination/'facelet_examples.png', dpi=160, bbox_inches='tight')
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--runs', nargs='+', required=True, type=Path)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--reference', type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    reports, all_rows = [], []
    for run in args.runs:
        summary = json.loads((run/'summary.json').read_text())
        rows = [json.loads(line) for line in (run/'records.jsonl').read_text().splitlines()]
        oracle_diagnostics = []
        for row in rows:
            case, _, _, _, _ = prepare_observation(row['index'], row['seed'], row['rho'], row['regime'])
            criterion = FaceletOverlapCriterion(case['parameters'], case['assignment'], case['center'], case['K'])
            if criterion.eligible.tolist() != row['criterion']['eligible_ids']:
                raise AssertionError('验收集合漂移，不能复用旧成绩')
            if not criterion.evaluate(case['parameters'])['passed']:
                raise AssertionError('GT自重叠未通过')
            for key in ('top1', 'best'):
                if row[key] is not None:
                    checked = criterion.evaluate(np.array(row[key+'_parameters']))
                    if (checked['passed'] != row[key]['passed'] or
                        abs(checked['min_iou']-row[key]['min_iou']) > 1e-9):
                        raise AssertionError('逐例IoU复核与原记录不一致')
            if row['rho'] == .002 and not row['set_pass']:
                # 仅解释失败原因；真值初值与身份绝不加入待测候选或修改召回统计。
                p, rms, _ = refine(case['parameters'], case['assignment'], np.array(row['input_pixels']),
                                   case['K'], case['center'])
                fitted = criterion.evaluate(p)
                oracle_diagnostics.append(dict(index=row['index'], seed=row['seed'], regime=row['regime'],
                    sigma_px=row['sigma_px'], set_best_min_iou=row['best']['min_iou'] if row['best'] else None,
                    gt_initialized_known_mapping_fit_min_iou=fitted['min_iou'],
                    gt_initialized_known_mapping_fit_pass=fitted['passed'], point_rms_px=rms,
                    note='oracle diagnostic only; not added to candidates or recall'))
        compact = []
        for row in rows:
            keys = ('index','seed','rho','regime','sigma_px','angles_gt','evaluable','gt_self_pass',
                    'candidate_count','set_pass','top1_pass','first_passing_rank','passing_candidates',
                    'solve_seconds','evaluation_seconds')
            compact.append({**{k: row[k] for k in keys}, 'eligible_ids': row['criterion']['eligible_ids'],
                            'exclusions': row['criterion']['exclusions'],
                            'best_min_iou': row['best']['min_iou'] if row['best'] else None,
                            'top1_min_iou': row['top1']['min_iou'] if row['top1'] else None})
        reports.append(dict(run=run.name, **summary, eligibility_reaudit_pass=True,
                            score_reaudit_pass=True, records=compact, oracle_diagnostics=oracle_diagnostics))
        all_rows.extend(rows)
    source_names = ('facelet_overlap_criterion.py', 'cube_pnp_noisy_candidates.py', 'benchmark_facelet_overlap.py')
    artifact = dict(config=asdict(OverlapConfig()), runs=reports,
                    source_sha256={name: hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
                                   for name in source_names})
    payload = json.dumps(artifact, indent=2)
    (args.output/'validation.json').write_text(payload, encoding='utf-8')
    if args.reference:
        args.reference.parent.mkdir(parents=True, exist_ok=True)
        args.reference.write_text(payload, encoding='utf-8')
    plot_examples(all_rows, args.output)
    print(json.dumps([{'run': r['run'], 'groups': r['groups']} for r in reports], indent=2))


if __name__ == '__main__':
    main()
