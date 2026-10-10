"""Same-state geometric timing and exact boolean comparison."""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]
for _path in (_ROOT / 'handoff_20260910' / 'rubiks-cube-perception',
              _ROOT / 'research_pose_v041_20260927', _ROOT / 'research_pose_v06_20260928'):
    sys.path.insert(0, str(_path))

import numpy as np

from core.utils.cube_model import CENTERS_3D, get_dynamic_corners
from tools.pose_speedup_v02.visibility_prepared import compute
from pose_v06.geometry_063 import compute_local


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--starts', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    a = p.parse_args()
    s = np.load(a.starts)
    print('starts structure', {k: s[k].shape for k in s.files})
    qstates = s['states'].reshape(-1, 8)
    K = (1920., 0., 640., 0., 1920., 360., 0., 0., 1.)
    corners = tuple(np.asarray(get_dynamic_corners('z', 0., 0.)).ravel())
    centers = tuple(np.asarray(CENTERS_3D).ravel())
    image = (1280, 720)
    funcs = {
        'original': lambda q: compute(tuple(q), K, image, corners, centers,
                                      dict(states=0, rays=0, triangle_preparations=0,
                                           original_triangle_preparations=0)),
        'local': lambda q: compute_local(tuple(q), K, image, corners, centers),
        'local_box': lambda q: compute_local(tuple(q), K, image, corners, centers, boxes=True),
    }
    masks = {name: [np.concatenate(fn(q)) for q in qstates]
             for name, fn in funcs.items()}
    diffs = {name: [i for i, (x, y) in enumerate(zip(masks['original'], vals))
                    if not np.array_equal(x, y)]
             for name, vals in masks.items() if name != 'original'}
    # Warm each path, then rotate measurement order to suppress thermal/order bias.
    for fn in funcs.values():
        for q in qstates[:20]:
            fn(q)
    rounds = []
    names = list(funcs)
    for repeat in range(3):
        for name in names[repeat:] + names[:repeat]:
            fn = funcs[name]
            readings = []
            for q in qstates:
                start = time.perf_counter_ns()
                fn(q)
                readings.append((time.perf_counter_ns() - start) / 1e6)
            rounds.append(dict(repeat=repeat, path=name,
                               p50_ms=float(np.percentile(readings, 50)),
                               p95_ms=float(np.percentile(readings, 95)),
                               total_ms=float(sum(readings))))
    result = dict(states=len(qstates), differences=diffs, rounds=rounds)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(result, indent=2), encoding='utf-8')
    print(json.dumps(result))
    if any(diffs.values()):
        raise SystemExit(1)


if __name__ == '__main__':
    main()
