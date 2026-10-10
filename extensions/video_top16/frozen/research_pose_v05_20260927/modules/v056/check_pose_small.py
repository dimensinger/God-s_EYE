"""Two recorded starts from one real observation; no fixed-set evaluation."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from tools.pose_speedup_v05.baseline import (BASE, CONFIG, DATA,
                                            prepare_legacy_config, read_json,
                                            read_jsonl)

prepare_legacy_config()

from modules.v056.batch_pose import (DEFAULT_SETTINGS, _checked_linearization,
                                     _step_scale, solve_starts_batch)  # noqa: E402
from tools.pose_speedup_v041.refine import (assign, candidate, input_points,
                                            in_distance_domain)  # noqa: E402
from tools.pose_speedup_v01.surface_guard import SurfaceGuard  # noqa: E402
from tools.pose_speedup_v041.residuals import vector_unmatched  # noqa: E402


def main():
    frame = 17
    obs = read_jsonl(DATA / 'observations.jsonl')[frame]
    frozen = read_json(BASE / 'pose/B' / f'{frame:04d}.json')
    starts = np.asarray(frozen['starts'], dtype=float)[[0, 4]]
    config = read_json(CONFIG)
    prediction = solve_starts_batch(obs, starts, config)
    data, _ = input_points(obs)
    guard = SurfaceGuard()
    parent_checks = []
    for i, q in enumerate(starts):
        score, _, support = assign(q, data)
        present = any(np.allclose(c['rvec'] + c['tvec'] +
                                     [np.radians(c['theta1_deg']),
                                      np.radians(c['theta2_deg'])], q,
                                     atol=1e-10, rtol=0)
                      for c in prediction['candidates'])
        # In the top-16 pool, every legal supported parent must be preserved.
        if support:
            assert present
        parent_checks.append(dict(parent=i, support=support,
                                  score=score, retained=present))
    candidate_checks = []
    for c in prediction['candidates']:
        q = np.r_[c['rvec'], c['tvec'],
                  np.radians([c['theta1_deg'], c['theta2_deg']])]
        score, _, support = assign(q, data)
        assert support > 0 and in_distance_domain(q, config)
        assert guard.valid(candidate(q), 'small_check')
        assert abs(score - c['observation_cost']) < 1e-7
        candidate_checks.append(dict(parent=c['parent_index'],
                                     source=c['source'], support=support,
                                     score=score))
    result = dict(frame=frame, starts=len(starts),
                  candidate_count=len(prediction['candidates']),
                  parent_checks=parent_checks,
                  candidate_checks=candidate_checks,
                  stage_counts=prediction['stage_counts'])
    target = Path(__file__).with_name('pose_small_checks.json')
    target.write_text(json.dumps(result, indent=2), encoding='utf-8')
    # Exercise the full 16-way interface on only this same frame.  This is a
    # contract check, not a fixed-set quality or formal speed measurement.
    full = solve_starts_batch(obs, frozen['starts'][:16], config)
    assert full['work_counts']['actual_start_slots'] == 16
    assert len(full['candidates']) <= 16
    for c in full['candidates']:
        q = np.r_[c['rvec'], c['tvec'],
                  np.radians([c['theta1_deg'], c['theta2_deg']])]
        score, _, support = assign(q, data)
        assert support > 0 and in_distance_domain(q, config)
        assert guard.valid(candidate(q), 'full16_small_check')
        assert abs(score - c['observation_cost']) < 1e-7
    full_result = dict(frame=frame, starts=16, candidates=len(full['candidates']),
                       work_counts=full['work_counts'],
                       stage_counts=full['stage_counts'])
    # Move one real start exactly to the permitted near-distance boundary.
    # The finite-difference probe must notice that one perturbation is outside
    # the domain and replace its smooth analytic derivative for this step.
    boundary_q = starts[0].copy()
    boundary_q[3:6] *= 15. / np.linalg.norm(boundary_q[3:6])
    _, frozen_slots, _ = assign(starts[0], data)
    boundary_counts = dict(probe_calls=0, boundary_fallbacks=0)
    _checked_linearization(boundary_q, data, frozen_slots,
                           _step_scale(boundary_q, 8),
                           vector_unmatched(data['weight']), 3., config,
                           SurfaceGuard(), DEFAULT_SETTINGS, boundary_counts)
    assert boundary_counts['boundary_fallbacks'] == 1
    full_result['constructed_boundary_check'] = boundary_counts
    Path(__file__).with_name('pose_16_checks.json').write_text(
        json.dumps(full_result, indent=2), encoding='utf-8')
    print(json.dumps(dict(frame=frame, starts=len(starts),
                          candidates=len(candidate_checks),
                          full_16_candidates=len(full['candidates']),
                          retained_parents=sum(x['retained'] for x in parent_checks),
                          coarse_steps=result['stage_counts']['coarse'].get('matrix_steps'),
                          strict_steps=result['stage_counts']['strict'].get('matrix_steps')),
                     indent=2))


if __name__ == '__main__':
    main()
