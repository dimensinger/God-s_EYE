"""含噪候选的预先固定测试协议：闭合、小角、大角、相消、缺层和缺锚。"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import math
from pathlib import Path
import sys

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parents[4]))
from core.shared import CENTERS_3D, CORNERS_3D_BASE, camera_matrix, get_dynamic_corners
from cube_pnp_noisy_candidates import solve_noisy_candidates, object_geometry, project_with_jacobian
from cube_pnp_symmetry import CUBE_Z_SYMMETRIES
from cube_2x2_unknown_correspondence import d4_assignment_key


PROTOCOL = 'n1-noisy-candidates-v3'
ANGLE_CASES = ((0., 0.), (3., -2.), (-4., 4.), (25., -20.), (-25., 20.),
               (30., 25.), (-30., -25.), (25., -25.))


def fixture(index):
    rng = np.random.default_rng(107003 + index * 71)
    angles = ANGLE_CASES[index % len(ANGLE_CASES)]
    # 固定两种2+2、1+3、3+1分布，角点从简单背面剔除集合采样。
    top_count = (2, 1, 3)[(index // len(ANGLE_CASES)) % 3]
    K = camera_matrix(800, 720)
    for _ in range(10000):
        R = Rotation.random(random_state=rng).as_matrix()
        rv = cv2.Rodrigues(R)[0].ravel()
        top_bottom = []
        for top in (True, False):
            angle = math.radians(-angles[0] if top else angles[1])
            c, s = math.cos(angle), math.sin(angle)
            rz = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.]])
            visible = []
            for j in range(4) if top else range(4, 8):
                normals = np.diag(np.sign(CORNERS_3D_BASE[j]))
                if np.any((normals @ rz.T @ R.T)[:, 2] < -.08):
                    visible.append(j)
            top_bottom.append(visible)
        centers = [j for j in (2, 3, 4, 5) if (R @ CENTERS_3D[j])[2] < -.3]
        if centers and len(top_bottom[0]) >= top_count and len(top_bottom[1]) >= 4-top_count:
            break
    ids = tuple(rng.choice(top_bottom[0], top_count, replace=False).tolist() +
                rng.choice(top_bottom[1], 4-top_count, replace=False).tolist())
    ids = tuple(np.array(ids)[rng.permutation(4)].tolist())
    center = int(rng.choice(centers))
    tv = np.r_[rng.uniform(-.4, .4, 2), rng.uniform(12., 18.)]
    return dict(index=index, angles=angles, assignment=ids, center=center,
                K=K, parameters=np.r_[rv, tv, np.deg2rad(angles)], layout=f'{top_count}+{4-top_count}')


def mapped_angles(candidate, case):
    """只作验收：在D4等价表示中恢复到GT身份，求解阶段不可访问。"""
    target = case['assignment']
    for symmetry in CUBE_Z_SYMMETRIES:
        cids = tuple(int(symmetry.corner_permutation[i]) for i in candidate.assignment)
        center = None if candidate.center_index is None else int(symmetry.center_permutation[candidate.center_index])
        if cids == target and center == case['center']:
            return np.array(symmetry.transform_thetas(*candidate.theta_deg)), symmetry.swaps_layers
    return None


def evaluate_candidate(candidate, case):
    transformed = mapped_angles(candidate, case)
    if transformed is None:
        return None
    angles, swaps = transformed
    truth = np.array(case['angles'])
    constrained = np.array([any(i < 4 for i in case['assignment']), any(i >= 4 for i in case['assignment'])])
    offaxis = case['center'] in (2, 3, 4, 5)
    statuses = list(candidate.observable['status'])
    if swaps:
        statuses.reverse()
    if not offaxis:
        uncertainty_ok = all(status != 'locally_observed' for status in statuses)
        return dict(pass_semantic=uncertainty_ok, uncertainty_ok=uncertainty_ok,
                    max_angle_error=None, estimated_angles=angles.tolist())
    uncertainty_ok = all(statuses[i] == 'unobserved' for i in range(2) if not constrained[i])
    checks = []
    for i in range(2):
        if not constrained[i]:
            continue
        if abs(truth[i]) <= 5:
            checks.append(abs(angles[i]) <= 8 + 1e-6)
        else:
            checks.append(angles[i] * truth[i] > 0 and abs(angles[i]) >= 8 - 1e-6)
    error = float(np.max(abs(angles[constrained] - truth[constrained]))) if np.any(constrained) else None
    return dict(pass_semantic=bool(all(checks) and uncertainty_ok), uncertainty_ok=uncertainty_ok,
                max_angle_error=error, estimated_angles=angles.tolist())


def prepare_observation(index, seed, rho, regime='full'):
    """复用模拟与噪声协议；真值只留在测试侧，不传给未知对应求解器。"""
    case = fixture(index)
    if regime == 'top_only':
        case['assignment'] = (0, 1, 2, 3)
    elif regime == 'bottom_only':
        case['assignment'] = (4, 5, 6, 7)
    elif regime == 'no_center':
        case['center'] = None
    elif regime == 'axis_center':
        R = cv2.Rodrigues(case['parameters'][:3])[0]
        case['center'] = 0 if (R @ CENTERS_3D[0])[2] < 0 else 1
    pixels, _ = project_with_jacobian(case['parameters'], case['assignment'], case['K'], case['center'])
    full = get_dynamic_corners('z', *case['angles'])
    projected = cv2.projectPoints(full, case['parameters'][:3], case['parameters'][3:6], case['K'], None)[0].reshape(-1, 2)
    scale = float(np.linalg.norm(np.ptp(projected, axis=0)))
    direction = np.random.default_rng(9031 + seed * 53 + index * 1009).normal(size=pixels.shape)
    direction /= np.sqrt(np.mean(direction**2))
    sigma = rho * scale
    noisy = pixels + sigma * direction
    return case, pixels, noisy, sigma, scale


def run_one(job):
    index, seed, rho, known, seeds_per_orbit, mode, regime = job
    case, pixels, noisy, sigma, scale = prepare_observation(index, seed, rho, regime)
    candidates, stats = solve_noisy_candidates(
        noisy[:4], noisy[4:], case['K'], sigma,
        assignments=[d4_assignment_key(case['assignment'])] if known else None,
        seeds_per_orbit=seeds_per_orbit, algebraic=mode != 'grid', grid=mode != 'algebraic')
    evaluated = [(c, evaluate_candidate(c, case)) for c in candidates]
    matching = [(c, e) for c, e in evaluated if e is not None]
    passing = [(c, e) for c, e in matching if e['pass_semantic']]
    errors = [e['max_angle_error'] for _, e in matching if e['max_angle_error'] is not None]
    top1 = evaluated[0][1] if evaluated else None
    axis_gt = cv2.Rodrigues(case['parameters'][:3])[0][:, 2]
    axis_errors = [math.degrees(math.acos(np.clip(abs(
        np.array(c.observable['axis_camera']) @ axis_gt), 0., 1.))) for c in candidates]
    return {
        'index': index, 'seed': seed, 'rho': rho, 'sigma_px': sigma, 'scale_px': scale,
        'max_point_noise_px': float(np.max(np.linalg.norm(noisy-pixels, axis=1))),
        'regime': regime, 'layout': case['layout'], 'angles_gt': case['angles'],
        'assignment_gt': case['assignment'], 'center_gt': case['center'],
        'known_orbit': known, 'mode': mode, 'semantic_recall': bool(passing),
        'mapping_recall': bool(matching), 'correct_mapping_candidates': len(matching),
        'best_angle_error_deg': min(errors, default=None),
        'angle10_recall': bool(errors and min(errors) <= 10),
        'top1_semantic': bool(top1 and top1['pass_semantic']),
        'axis10_recall': bool(axis_errors and min(axis_errors) <= 10),
        'axis5_recall': bool(axis_errors and min(axis_errors) <= 5),
        'min_axis_error_deg': min(axis_errors, default=None),
        'top1_axis_error_deg': axis_errors[0] if axis_errors else None,
        'top1_axis_local_std_deg': candidates[0].observable['axis_linearized_std_deg'] if candidates else None,
        'matching_estimates': [e for _, e in matching],
        'candidate_support_patterns': sorted({tuple(c.observable['absent_layers']) for c in candidates}),
        **stats,
    }


def aggregate(records):
    groups = []
    for regime, rho in sorted({(r['regime'], r['rho']) for r in records}):
        rows = [r for r in records if r['rho'] == rho and r['regime'] == regime]
        errors = [r['best_angle_error_deg'] for r in rows if r['best_angle_error_deg'] is not None]
        groups.append(dict(regime=regime, rho=rho, n=len(rows),
                           semantic_recall=sum(r['semantic_recall'] for r in rows)/len(rows),
                           mapping_recall=sum(r['mapping_recall'] for r in rows)/len(rows),
                           top1_semantic=sum(r['top1_semantic'] for r in rows)/len(rows),
                           axis10_recall=sum(r.get('axis10_recall',False) for r in rows)/len(rows),
                           axis5_recall=sum(r.get('axis5_recall',False) for r in rows)/len(rows),
                           top1_axis10=sum(r.get('top1_axis_error_deg') is not None and
                                          r['top1_axis_error_deg'] <= 10 for r in rows)/len(rows),
                           axis_ambiguity_rate=sum(r.get('axis_ambiguous',False) for r in rows)/len(rows),
                           angle_error_p95=float(np.percentile(errors,95)) if errors else None,
                           candidates_p50=float(np.median([r['candidates'] for r in rows])),
                           candidates_p95=float(np.percentile([r['candidates'] for r in rows],95)),
                           seconds_p50=float(np.median([r['seconds'] for r in rows])),
                           sigma_px_min=min(r['sigma_px'] for r in rows),sigma_px_max=max(r['sigma_px'] for r in rows)))
    return groups


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cases',type=int,default=24)
    parser.add_argument('--start',type=int,default=0)
    parser.add_argument('--seeds',default='0,1')
    parser.add_argument('--rhos',default='0,0.001,0.002,0.004,0.008')
    parser.add_argument('--known-orbit',action='store_true')
    parser.add_argument('--seeds-per-orbit',type=int,default=4)
    parser.add_argument('--mode',choices=('hybrid','grid','algebraic'),default='hybrid')
    parser.add_argument('--regimes',default='full')
    parser.add_argument('--workers',type=int,default=1)
    parser.add_argument('--output',type=Path,default=Path(__file__).parent/'output'/'noisy_candidates')
    args = parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=True)
    jobs=[(i,seed,rho,args.known_orbit,args.seeds_per_orbit,args.mode,regime)
          for regime in args.regimes.split(',') for i in range(args.start,args.start+args.cases)
          for seed in map(int,args.seeds.split(',')) for rho in map(float,args.rhos.split(','))]
    records=[]
    with (args.output/'records.jsonl').open('w') as stream:
        if args.workers>1:
            with ProcessPoolExecutor(args.workers) as executor:
                futures=[executor.submit(run_one,job) for job in jobs]
                iterator=(future.result() for future in as_completed(futures))
                for row in iterator:
                    records.append(row);stream.write(json.dumps(row)+'\n');stream.flush()
                    print(len(records), '/', len(jobs),row['index'],row['rho'],row['semantic_recall'],row['candidates'],round(row['seconds'],2),flush=True)
        else:
            for job in jobs:
                row=run_one(job);records.append(row);stream.write(json.dumps(row)+'\n');stream.flush()
                print(len(records), '/', len(jobs),row['index'],row['rho'],row['semantic_recall'],row['candidates'],round(row['seconds'],2),flush=True)
    summary={'protocol':PROTOCOL,'options':{k:str(v) if isinstance(v,Path) else v for k,v in vars(args).items()},
             'groups':aggregate(records),'failures':[r for r in records if not r['semantic_recall']]}
    (args.output/'summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
    print(json.dumps(summary['groups'],indent=2))


if __name__ == '__main__':
    main()
