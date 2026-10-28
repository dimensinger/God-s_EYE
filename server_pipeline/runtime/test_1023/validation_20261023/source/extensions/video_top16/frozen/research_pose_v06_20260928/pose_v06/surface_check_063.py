"""Same-start safety and small timing check for the positive-depth shortcut."""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]
for _path in (_ROOT / 'handoff_20260910' / 'rubiks-cube-perception',
              _ROOT / 'research_pose_v041_20260927',
              _ROOT / 'research_pose_v06_20260928'):
    sys.path.insert(0, str(_path))

import numpy as np

from pose_v06.geometry_063 import FastSurfaceGuard
from tools.pose_speedup_v01.surface_guard import SurfaceGuard
from tools.pose_speedup_v041.refine import candidate


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--starts', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    a = p.parse_args()
    states = np.load(a.starts)['states'].reshape(-1, 8)
    cases = [candidate(q) for q in states]
    timings = {}
    outputs = {}
    quick = 0
    for name, guard_type in (('original', SurfaceGuard), ('fast', FastSurfaceGuard)):
        times = []
        accepted = []
        for repeat in range(3):
            guard = guard_type()
            t0 = time.perf_counter_ns()
            accepted.append([guard.valid(c, 'check') for c in cases])
            times.append((time.perf_counter_ns() - t0) / 1e6)
            quick = guard.quick_accepts if name == 'fast' else quick
        timings[name] = times
        outputs[name] = accepted
    differences = sum(x != y for x, y in zip(outputs['original'][0], outputs['fast'][0]))
    report = dict(states=len(states), differences=differences, quick_accepts=quick,
                  timing_ms=timings)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(json.dumps(report))
    if differences:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
