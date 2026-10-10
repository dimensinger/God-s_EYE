"""Independent geometry comparison for v0.6.3; no GT used."""
from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path
import sys

_ROOT = Path(__file__).resolve().parents[2]
for _path in (_ROOT / 'handoff_20260910' / 'rubiks-cube-perception',
              _ROOT / 'research_pose_v041_20260927', _ROOT / 'research_pose_v06_20260928'):
    sys.path.insert(0, str(_path))

import numpy as np

from core.utils.cube_model import CENTERS_3D, get_dynamic_corners
from tools.pose_speedup_v01.surface_guard import SurfaceGuard
from tools.pose_speedup_v02.visibility_prepared import compute
from tools.pose_speedup_v041.refine import candidate
from pose_v06.geometry_063 import FastSurfaceGuard, compute_local, geometry_contract


K = np.asarray([[1920., 0., 640.], [0., 1920., 360.], [0., 0., 1.]])
BASE = tuple(np.asarray(get_dynamic_corners('z', 0., 0.)).ravel())
CENTERS = tuple(np.asarray(CENTERS_3D).ravel())
IMAGE = (1280, 720)


def input_state(q):
    return tuple(q), tuple(K.ravel()), IMAGE, BASE, CENTERS


def compare(q, report, rows, kind):
    args = input_state(q)
    baseline = compute(*args, dict(states=0, rays=0, triangle_preparations=0,
                                   original_triangle_preparations=0))
    old_mask = np.concatenate(baseline)
    no_box = np.concatenate(compute_local(*args, report['plain'], boxes=False))
    boxed = np.concatenate(compute_local(*args, report['box'], boxes=True))
    baseline_guard = SurfaceGuard().valid(candidate(q), kind)
    fast_guard = FastSurfaceGuard().valid(candidate(q), kind)
    if not (np.array_equal(old_mask, no_box) and np.array_equal(old_mask, boxed)
            and baseline_guard == fast_guard):
        rows.append(dict(kind=kind, q=json.dumps(q.tolist()),
                         old_mask=''.join(map(str, old_mask.astype(int))),
                         plain_mask=''.join(map(str, no_box.astype(int))),
                         boxed_mask=''.join(map(str, boxed.astype(int))),
                         old_surface=baseline_guard, fast_surface=fast_guard))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--count', type=int, default=10000)
    parser.add_argument('--boundary-pairs', type=int, default=500)
    parser.add_argument('--targeted-pairs-per-kind', type=int, default=100)
    parser.add_argument('--trace', type=Path)
    parser.add_argument('--out', type=Path, required=True)
    a = parser.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / 'geometry_contract.json').write_text(
        json.dumps(geometry_contract(), indent=2), encoding='utf-8')
    rng = np.random.default_rng(2026092863)
    report = dict(plain={}, box={})
    differences = []
    start = time.perf_counter()
    for _ in range(a.count):
        q = np.r_[rng.uniform(-3.14, 3.14, 3),
                  rng.uniform(-4., 4., 2), rng.uniform(2.4, 60.),
                  rng.uniform(-1.57, 1.57, 2)]
        compare(q, report, differences, 'random')
    # Each perturbation pair straddles a possible numeric or geometric boundary.
    # Depth, frame edge, zero face angle and near quarter-turn are represented.
    for _ in range(a.boundary_pairs):
        q = np.r_[rng.uniform(-3.14, 3.14, 3),
                  rng.uniform(-5., 5., 2), rng.uniform(1e-7, 10.),
                  rng.choice([-np.pi/2, 0., np.pi/2], 2)]
        axis = int(rng.integers(3, 8))
        q1 = q.copy(); q2 = q.copy()
        q1[axis] -= 1e-8; q2[axis] += 1e-8
        compare(q1, report, differences, 'boundary_minus')
        compare(q2, report, differences, 'boundary_plus')
    targeted = 0
    for family in ('left_edge', 'right_edge', 'top_edge', 'bottom_edge',
                   'camera_plane', 'quarter_turn', 'near_parallel'):
        for _ in range(a.targeted_pairs_per_kind):
            q = np.r_[np.zeros(3), np.zeros(2), rng.uniform(5., 20.),
                      rng.uniform(-1.5, 1.5, 2)]
            if family in ('left_edge', 'right_edge', 'top_edge', 'bottom_edge'):
                target = np.asarray(BASE).reshape(8, 3)[int(rng.integers(8))]
                q[6:8] = 0.
                camera_z = target[2] + q[5]
                if family in ('left_edge', 'right_edge'):
                    u = 0. if family == 'left_edge' else 1280.
                    q[3] = (u - 640.) * camera_z / 1920. - target[0]
                    coordinate = 3
                else:
                    v = 0. if family == 'top_edge' else 720.
                    q[4] = (v - 360.) * camera_z / 1920. - target[1]
                    coordinate = 4
            elif family == 'camera_plane':
                target = np.asarray(BASE).reshape(8, 3)[int(rng.integers(8))]
                q[5] = -target[2] + 1e-6
                coordinate = 5
            elif family == 'quarter_turn':
                q[6] = float(rng.choice([-np.pi/2, 0., np.pi/2]))
                coordinate = 6
            else:
                q[1] = np.pi / 2.
                coordinate = 1
            q1 = q.copy(); q2 = q.copy()
            delta = 1e-9 if family != 'near_parallel' else 1e-8
            q1[coordinate] -= delta; q2[coordinate] += delta
            compare(q1, report, differences, family + '_minus')
            compare(q2, report, differences, family + '_plus')
            targeted += 2
    trace_count = 0
    if a.trace is not None:
        trace = np.load(a.trace)
        for q in np.asarray(trace['q'], float).reshape(-1, 8):
            compare(q, report, differences, 'reference_trace')
            trace_count += 1
    duration = time.perf_counter() - start
    with (a.out / 'visibility_diff.csv').open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=['kind', 'q', 'old_mask', 'plain_mask',
                                               'boxed_mask', 'old_surface', 'fast_surface'])
        writer.writeheader(); writer.writerows(differences)
    summary = dict(random=a.count, boundary=a.boundary_pairs*2,
                   targeted=targeted, trace=trace_count,
                   differences=len(differences), elapsed_s=duration,
                   plain=report['plain'], box=report['box'])
    (a.out / 'surface_checks.json').write_text(json.dumps(summary, indent=2),
                                               encoding='utf-8')
    print(json.dumps(summary))
    if differences:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
