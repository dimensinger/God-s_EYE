"""生成含噪旋转轴诊断图及可移植的紧凑验收记录。"""
from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path

import cv2
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from benchmark_cube_pnp_noisy_candidates import prepare_observation, aggregate
from cube_pnp_noisy_candidates import solve_noisy_candidates, project_with_jacobian, object_geometry


def plot_examples(destination):
    """三个不同测试视角的例子；真值仅用于绘图评价，不参与求解。"""
    fig = plt.figure(figsize=(15, 9), layout='constrained')
    examples = [(120, 'full', 'Closed cube'), (125, 'full', 'Twisted cube'),
                (125, 'no_center', 'Same twisted view, no center')]
    exported = []
    for col, (index, regime, title) in enumerate(examples):
        case, clean, noisy, sigma, scale = prepare_observation(index, 11, .002, regime)
        candidates, stats = solve_noisy_candidates(noisy[:4], noisy[4:], case['K'], sigma)
        axis_gt = cv2.Rodrigues(case['parameters'][:3])[0][:, 2]
        axes = np.array([c.observable['axis_camera'] for c in candidates])
        errors = np.rad2deg(np.arccos(np.clip(abs(axes @ axis_gt), 0, 1)))
        nearest = candidates[int(np.argmin(errors))]
        ax = fig.add_subplot(2, 3, col+1)
        all_corners, _ = object_geometry(tuple(range(8)), case['parameters'][6:])
        all_pixels = cv2.projectPoints(all_corners, case['parameters'][:3],
                                     case['parameters'][3:6], case['K'], None)[0].reshape(-1, 2)
        ax.scatter(all_pixels[:, 0], all_pixels[:, 1], c='#c1c7cc', s=25, label='Full GT corners')
        ax.scatter(clean[:, 0], clean[:, 1], facecolors='none', edgecolors='#22804d',
                   s=85, label='Clean observations')
        ax.scatter(noisy[:, 0], noisy[:, 1], c='#db8c24', marker='+', s=80, label='Noisy input')
        for candidate, color, label in [(candidates[0], '#c64143', 'Lowest residual fit'),
                                         (nearest, '#3469b7', 'Nearest axis (oracle display)')]:
            projected, _ = project_with_jacobian(candidate.parameters, candidate.assignment,
                                                 case['K'], candidate.center_index)
            ax.scatter(projected[:, 0], projected[:, 1], edgecolors=color, facecolors='none',
                       marker='s', s=40, label=label)
        ax.set_title(f'{title}\nGT angles {case["angles"]}; sigma = {sigma:.2f} px')
        ax.set_xlabel('image x / px'); ax.set_ylabel('image y / px')
        ax.invert_yaxis(); ax.set_aspect('equal'); ax.grid(alpha=.15)
        if col == 0:
            ax.legend(fontsize=8, loc='best')
        ax3 = fig.add_subplot(2, 3, col+4, projection='3d')
        for group in stats['axis_hypotheses']:
            a = np.array(group['axis_camera'])
            ax3.plot(*np.outer([-1, 1], a).T, c='#949ca5', lw=1, alpha=.6)
        for a, color, label in [(axis_gt, '#22804d', 'GT axis'),
                                (axes[0], '#c64143', 'Lowest residual axis')]:
            ax3.plot(*np.outer([-1, 1], a).T, color=color, lw=3, label=label)
        ax3.set(xlim=(-1, 1), ylim=(-1, 1), zlim=(-1, 1), xlabel='camera x',
                ylabel='camera y', zlabel='camera z')
        ax3.set_box_aspect((1, 1, 1))
        ax3.set_xticks([-1, 0, 1]); ax3.set_yticks([-1, 0, 1]); ax3.set_zticks([-1, 0, 1])
        ax3.set_title(f'{len(stats["axis_hypotheses"])} axis clusters; {len(candidates)} candidates\n'
                      f'top-1 axis error {errors[0]:.2f} deg; best in set {min(errors):.2f} deg', fontsize=10)
        if col == 0:
            ax3.legend(fontsize=8)
        exported.append({'index': index, 'seed': 11, 'rho': .002, 'regime': regime,
                         'sigma_px': sigma, 'cube_diagonal_px': scale,
                         'input_corners': noisy[:4].tolist(), 'input_centers': noisy[4:].tolist(),
                         'K': case['K'].tolist(), 'stats': stats,
                         'candidates': [{**asdict(c), 'parameters': c.parameters.tolist(),
                                         'reported_theta_deg': c.reported_theta_deg} for c in candidates]})
    fig.suptitle('Local stability does not establish a unique rotation axis', fontsize=16)
    fig.savefig(destination / 'axis_examples.png', dpi=160, bbox_inches='tight')
    plt.close(fig)
    (destination / 'axis_examples.json').write_text(json.dumps(exported, indent=2), encoding='utf-8')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--runs', nargs='+', type=Path, required=True)
    parser.add_argument('--output', type=Path, default=Path(__file__).parent/'output'/'n1_axis_report')
    parser.add_argument('--examples', action='store_true')
    parser.add_argument('--reference', type=Path, help='额外保存一份可进入Git的紧凑验收JSON')
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    report = []
    for run in args.runs:
        rows = [json.loads(line) for line in (run/'records.jsonl').read_text().splitlines()]
        source = json.loads((run/'summary.json').read_text())
        single = [r for r in rows if not r.get('axis_ambiguous', True) and r['candidates'] > 0]
        report.append({'run': run.name, 'protocol': source['protocol'], 'options': source['options'],
                       'groups': aggregate(rows), 'single_cluster_count': len(single),
                       'single_cluster_axis10_count': sum(r['top1_axis_error_deg'] <= 10 for r in single),
                       'missing_flag_recall_count': sum(any(e['uncertainty_ok'] for e in r['matching_estimates']) for r in rows),
                       'records': [{k: r[k] for k in ('index', 'seed', 'rho', 'regime', 'angles_gt',
                                   'semantic_recall', 'mapping_recall', 'axis10_recall', 'axis5_recall',
                                   'min_axis_error_deg', 'top1_axis_error_deg', 'top1_axis_local_std_deg',
                                   'axis_status', 'axis_ambiguous', 'support_ambiguous', 'candidates', 'seconds')}
                                   for r in rows]})
    (args.output/'validation.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    if args.reference is not None:
        args.reference.parent.mkdir(parents=True, exist_ok=True)
        args.reference.write_text(json.dumps(report, indent=2), encoding='utf-8')
    full_rows = [r for run in report for r in run['records'] if r['regime'] == 'full']
    if full_rows:
        fig, axs = plt.subplots(1, 2, figsize=(11, 4.6), layout='constrained')
        levels = sorted({r['rho'] for r in full_rows})
        for rho in levels:
            rows = [r for r in full_rows if r['rho'] == rho]
            axs[0].scatter([r['top1_axis_local_std_deg'] for r in rows],
                           [r['top1_axis_error_deg'] for r in rows], label=f'rho={rho:g}', alpha=.7, s=22)
        axs[0].set(xlabel='Local predicted axis standard deviation / deg',
                   ylabel='Top-1 actual axis error / deg', title='Local precision can hide a wrong axis')
        axs[0].axhline(10, color='gray', ls='--'); axs[0].legend()
        for key, label in [('axis10_recall', 'Candidate set: axis within 10 deg'),
                           ('axis5_recall', 'Candidate set: axis within 5 deg'),
                           ('axis_ambiguous', 'Multiple axis clusters found')]:
            axs[1].plot(levels, [np.mean([r[key] for r in full_rows if r['rho'] == rho]) for rho in levels],
                        marker='o', label=label)
        axs[1].plot(levels, [np.mean([r['top1_axis_error_deg'] <= 10 for r in full_rows if r['rho'] == rho])
                             for rho in levels], marker='o', label='Top-1: axis within 10 deg')
        axs[1].set(xlabel='Coordinate noise RMS / cube diagonal', ylabel='Fraction', ylim=(0, 1.06),
                   title='Candidate recall is not unique recovery')
        axs[1].legend(fontsize=8, loc='lower left')
        for ax in axs: ax.grid(alpha=.2)
        fig.savefig(args.output/'axis_validation.png', dpi=160); plt.close(fig)
    if args.examples:
        plot_examples(args.output)
    print(args.output)


if __name__ == '__main__':
    main()
