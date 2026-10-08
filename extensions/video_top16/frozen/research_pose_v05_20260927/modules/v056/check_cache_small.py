"""Exact matching and short paired check for the one allowed cache revision."""
from __future__ import annotations

import json
import time
from pathlib import Path

import cv2
import numpy as np

from tools.pose_speedup_v05.baseline import (BASE, CONFIG, DATA,
                                            prepare_legacy_config, read_json,
                                            read_jsonl)
prepare_legacy_config()

from modules.v056.batch_pose import DEFAULT_SETTINGS, solve_starts_batch  # noqa: E402
from modules.v056.geometry_cache import ExactPoseCache  # noqa: E402
from tools.pose_speedup_v041.coarse import wide_assign  # noqa: E402
from tools.pose_speedup_v041.refine import assign, input_points  # noqa: E402

HERE = Path(__file__).resolve().parent
V2 = read_json(HERE / 'batch_solver_config_v2.json')


def measured(obs, starts, cfg, settings):
    before = time.perf_counter()
    output = solve_starts_batch(obs, starts, cfg, batch_settings=settings)
    return (time.perf_counter() - before) * 1000., output


def main():
    cv2.setNumThreads(1)
    obs = read_jsonl(DATA / 'observations.jsonl')
    cfg = read_json(CONFIG)
    checks = []
    for idx in (17, 66, 68):
        starts = read_json(BASE / 'pose/B' / f'{idx:04d}.json')['starts'][:16]
        data, _ = input_points(obs[idx])
        cache = ExactPoseCache(data)
        for q in starts:
            for phase, reference in (('strict', lambda x: assign(x, data)),
                                     ('coarse', lambda x: wide_assign(x, data, cfg['coarse']))):
                original = reference(q)
                cached = cache.assign(q, phase, cfg)
                assert abs(original[0] - cached[0]) <= 1e-12
                assert np.array_equal(original[1], cached[1])
                assert original[2] == cached[2]
                checks.append(dict(frame=idx, phase=phase, score_abs_diff=abs(original[0]-cached[0])))
    # Same-process short comparison, alternating order.  Diagnostic only.
    paired = []
    for order, idx in enumerate((17, 66, 68)):
        starts = read_json(BASE / 'pose/B' / f'{idx:04d}.json')['starts'][:16]
        methods = [('first', DEFAULT_SETTINGS), ('cached', V2)]
        if order % 2:
            methods.reverse()
        row = dict(frame=idx)
        for name, settings in methods:
            ms, result = measured(obs[idx], starts, cfg, settings)
            row[name] = dict(ms=ms,
                             candidate_ids=[c['candidate_id'] for c in result['candidates']],
                             scores=[c['observation_cost'] for c in result['candidates']],
                             stage_counts=result['stage_counts'])
        assert row['first']['candidate_ids'] == row['cached']['candidate_ids']
        assert np.allclose(row['first']['scores'], row['cached']['scores'], atol=1e-12, rtol=0)
        paired.append(row)
        print(f'{idx}: first {row["first"]["ms"]:.1f}ms, '
              f'cached {row["cached"]["ms"]:.1f}ms', flush=True)
    output = dict(match_checks=len(checks),
                  maximum_match_score_difference=max(x['score_abs_diff'] for x in checks),
                  paired=paired)
    (HERE / 'cache_small_checks.json').write_text(json.dumps(output,indent=2), encoding='utf-8')
    print(json.dumps(dict(match_checks=len(checks),
                          cached_faster_frames=sum(r['cached']['ms']<r['first']['ms'] for r in paired),
                          paired_differences_ms=[r['cached']['ms']-r['first']['ms'] for r in paired]),
                     indent=2),flush=True)


if __name__ == '__main__':
    main()
