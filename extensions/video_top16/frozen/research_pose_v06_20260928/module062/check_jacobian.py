"""Compare direct derivative for frozen associations without timing the JIT build."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

WORK = Path(__file__).resolve().parents[1]
ROOT = WORK.parent
for source in (WORK, ROOT / "handoff_20260910/rubiks-cube-perception",
               ROOT / "research_pose_v041_20260927",
               ROOT / "research_pose_v05_20260927"):
    sys.path.insert(0, str(source))

from module062.compiled_core import frozen_residual_and_jacobian, state
from modules.v055.jacobian import frozen_residual_and_jacobian as reference


def main() -> None:
    rng = np.random.default_rng(2026092802)
    K = np.array([[1920., 0., 640.], [0., 1920., 360.], [0., 0., 1.]])
    rows = []
    for index in range(80):
        axis = rng.normal(size=3)
        axis /= np.linalg.norm(axis)
        q = np.r_[axis*rng.uniform(.001, 3.1), rng.uniform(-2., 2., 2),
                  rng.uniform(20., 50.), rng.uniform(-.7, .7, 2)]
        uv, mask, _ = state(q, K, (1280, 720))
        n = int(rng.integers(1, 17))
        slots = rng.choice(np.arange(-1, 14), size=n).astype(int)
        xy = uv[np.maximum(slots, 0)] + rng.normal(0., 8., (n, 2))
        weight = rng.uniform(.05, 1., n)
        p = 6 if index % 2 else 8
        delta = np.r_[np.full(3, np.radians(20.)), np.full(3, 4.5),
                      np.full(2, np.radians(20.))][:p]
        unmatched = rng.uniform(.1, 2., (n, 2))
        sigma = 40. if p == 6 else 3.
        old_r, old_j = reference(q, K, xy, weight, slots, delta,
                                 unmatched, sigma, mask)
        new_r, new_j = frozen_residual_and_jacobian(
            q, K, xy, weight, slots, delta, unmatched, sigma, mask)
        rows.append((float(np.max(np.abs(old_r-new_r))),
                     float(np.max(np.abs(old_j-new_j)))))
    summary = dict(n=len(rows), max_residual_delta=max(v[0] for v in rows),
                   max_jacobian_delta=max(v[1] for v in rows))
    path = WORK / "artifacts/062/jacobian_checks.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
