"""Numerical comparison of the isolated compiled geometry against v0.5."""
from __future__ import annotations

import csv
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

WORK = Path(__file__).resolve().parents[1]
ROOT = WORK.parent
REPO = ROOT / "handoff_20260910/rubiks-cube-perception"
V41 = ROOT / "research_pose_v041_20260927"
V5 = ROOT / "research_pose_v05_20260927"
for source in (str(WORK), str(REPO), str(V41), str(V5)):
    if source not in sys.path:
        sys.path.insert(0, source)

from module062.compiled_core import state
from tools.pose_speedup_v041.geometry import project, visible


def main() -> None:
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    import cv2
    cv2.setNumThreads(1)
    rng = np.random.default_rng(20260928)
    K = np.array([[1920., 0., 640.], [0., 1920., 360.], [0., 0., 1.]])
    image = (1280, 720)
    states = []
    states.append(np.array([0., 0., 0., 0., 0., 30., 0., 0.]))
    states.append(np.array([np.pi-1e-10, 0., 0., 0., 0., 30., .5, -.5]))
    for _ in range(150):
        axis = rng.normal(size=3)
        axis /= np.linalg.norm(axis)
        rotation = axis * rng.uniform(0., np.pi)
        states.append(np.r_[rotation, rng.uniform(-3., 3., 2),
                            rng.uniform(16., 50.), rng.uniform(-.8, .8, 2)])
    frozen = WORK / "artifacts/061/starts_fixed20.npz"
    if frozen.exists():
        with np.load(frozen, allow_pickle=False) as pack:
            states.extend(np.asarray(pack["states"], dtype=float).reshape(-1, 8))
    path = WORK / "artifacts/062"
    path.mkdir(parents=True, exist_ok=True)
    rows = []
    t0 = time.perf_counter()
    state(states[0], K, image)
    compilation_ms = (time.perf_counter() - t0) * 1000.
    for i, q in enumerate(states):
        uv, mask, near = state(q, K, image)
        old_uv, _ = project(q, K)
        old_mask = visible(q, K, image)
        rows.append(dict(index=i, max_projection_px=float(np.max(np.abs(uv-old_uv))),
                         visibility_equal=bool(np.array_equal(mask, old_mask)),
                         differing_points=" ".join(map(str, np.flatnonzero(mask != old_mask))),
                         near_boundary=bool(near)))
    with (path / "core_checks.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    summary = dict(n=len(rows), visibility_equal=sum(row["visibility_equal"] for row in rows),
                   max_projection_px=max(row["max_projection_px"] for row in rows),
                   near_boundary=sum(row["near_boundary"] for row in rows),
                   compilation_ms=compilation_ms)
    # A component timing excludes first compilation; each path sees identical q.
    t1 = time.perf_counter()
    for q in states:
        state(q, K, image)
    summary["compiled_geometry_ms_per_state"] = (time.perf_counter()-t1)*1000/len(states)
    t2 = time.perf_counter()
    for q in states:
        project(q, K)
        visible(q, K, image)
    summary["reference_geometry_ms_per_state"] = (time.perf_counter()-t2)*1000/len(states)
    (path / "core_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
