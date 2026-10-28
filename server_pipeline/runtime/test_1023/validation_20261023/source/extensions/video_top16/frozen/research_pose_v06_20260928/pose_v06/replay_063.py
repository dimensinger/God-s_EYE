"""Replay fixed R1 starts with the experimental geometry, then compare outputs."""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import json
import sys
import time
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]
for _path in (_ROOT / 'handoff_20260910' / 'rubiks-cube-perception',
              _ROOT / 'research_pose_v041_20260927',
              _ROOT / 'research_pose_v05_20260927',
              _ROOT / 'research_pose_v06_20260928'):
    sys.path.insert(0, str(_path))

import numpy as np

from pose_v06.reference import Reference
from pose_v06.geometry_063 import compute_local, FastSurfaceGuard
from tools.pose_speedup_v041 import geometry
from modules.v056 import batch_pose


@contextmanager
def local_geometry(*, use_local: bool, boxes: bool, fast_surface: bool):
    original_compute = geometry.compute
    original_guard = batch_pose.SurfaceGuard
    if use_local:
        geometry.compute = lambda q, k, image, corners, centers, report: compute_local(
            q, k, image, corners, centers, report, boxes=boxes)
    if fast_surface:
        batch_pose.SurfaceGuard = FastSurfaceGuard
    try:
        yield
    finally:
        geometry.compute = original_compute
        batch_pose.SurfaceGuard = original_guard


def comparable(result):
    return dict(status=result['status'],
                candidates=[np.r_[c['rvec'], c['tvec'],
                                  np.radians([c['theta1_deg'], c['theta2_deg']])]
                            for c in result['candidates']])


def comparison(a, b):
    x, y = comparable(a), comparable(b)
    if x['status'] != y['status'] or len(x['candidates']) != len(y['candidates']):
        return dict(same=False, reason='status_or_count', max_delta=None)
    delta = max((float(np.max(np.abs(p-q))) for p, q in zip(x['candidates'], y['candidates'])),
                default=0.)
    return dict(same=delta <= 1e-6, reason='numeric', max_delta=delta)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--starts', type=Path, required=True)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--limit', type=int, default=20)
    parser.add_argument('--repeats', type=int, default=3)
    parser.add_argument('--mode', choices=('surface', 'local', 'local_box',
                                           'local_box_surface'), default='local_box_surface')
    args = parser.parse_args()
    source = np.load(args.starts)
    ref = Reference(args.config)
    counts = source['counts'].astype(int)
    offsets = np.r_[0, counts.cumsum()]
    rows = []
    variant = dict(use_local=args.mode != 'surface',
                   boxes=args.mode in ('local_box', 'local_box_surface'),
                   fast_surface=args.mode in ('surface', 'local_box_surface'))
    for repeat in range(args.repeats):
        for j in range(min(args.limit, len(counts))):
            frame = int(source['frame_indices'][j])
            observation = ref.observations[frame]
            current, _, _ = ref.select(observation)
            starts = list(source['states'][offsets[j]:offsets[j+1]])
            records = {}
            order = ('old', 'new') if (repeat + j) % 2 == 0 else ('new', 'old')
            for name in order:
                t0 = time.perf_counter()
                if name == 'new':
                    with local_geometry(**variant):
                        records[name] = ref.adjust_same_starts(current, starts)
                else:
                    records[name] = ref.adjust_same_starts(current, starts)
                records[name + '_ms'] = (time.perf_counter()-t0)*1000
            outcome = comparison(records['old'], records['new'])
            rows.append(dict(repeat=repeat, frame=frame,
                             frame_key=str(source['frame_keys'][j]),
                             old_ms=records['old_ms'], new_ms=records['new_ms'],
                             **outcome))
            print(json.dumps(rows[-1]), flush=True)
    report = dict(frames=len(rows), same=sum(x['same'] for x in rows),
                  mode=args.mode, rows=rows)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2), encoding='utf-8')
    if report['same'] != report['frames']:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
