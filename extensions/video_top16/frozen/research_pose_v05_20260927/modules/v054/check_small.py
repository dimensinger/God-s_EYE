"""Fast local checks; no fixed-100 or full-500 evaluation."""

import json
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
OLD = ROOT / "research_pose_v041_20260927"
for path in (ROOT / "research_pose_v05_20260927", OLD,
             ROOT / "research_pose_v042_20260927",
             ROOT / "research_pose_v0421_20260927",
             ROOT / "handoff_20260910/rubiks-cube-perception"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))
os.environ["POSE_V041_CONFIG"] = str(OLD / "configs/pose_speedup_v041/f1920_coarse.json")

from modules.v054.lazy_assignment import (
    exact_assignment, lazy_rank, lower_bound, lower_bounds_batch,
    reference_cost_matrix, select_pool_lazy, select_pool_lazy_vectorized,
)
from tools.pose_speedup_v041.common import read
from tools.pose_speedup_v041.geometry import anchors, project, to_camera, visible
from tools.pose_speedup_v041.refine import assign, candidate, in_distance_domain, input_points
from tools.pose_speedup_v01.surface_guard import SurfaceGuard


def fake_q(offset):
    q = np.zeros(8)
    q[3] = offset
    q[5] = 30.0
    return q


def check_heap():
    # The best template id is resolved first even when its bound is loose.
    values = {7: (2.0, 1, fake_q(0)), 3: (2.0, 1, fake_q(10)),
              9: (1.0, 0, fake_q(20)), 2: (4.0, 1, fake_q(30))}
    items = [(0.0, 7, 7), (1.9, 3, 3), (0.0, 9, 9), (3.9, 2, 2)]
    kept, counts = lazy_rank(items, lambda index: values[index], limit=3)
    assert [row[1] for row in kept] == [3, 7, 2]
    assert counts["exact_assignments"] == 4

    # Similar states must not count towards the 16 distinct answers.
    items = [(0.0, index, index) for index in range(18)]
    def score(index):
        return float(index), 1, fake_q(10.0 if index < 17 else 30.0)
    kept, counts = lazy_rank(items, score, limit=16)
    assert [row[1] for row in kept] == [0, 17]
    assert counts["exact_assignments"] == 18

    # Several candidates may have no possible match; they must never fill a
    # slot, even if their exact cost ties with a supported candidate.
    items = [(0.0, 4, 4), (0.0, 1, 1), (0.0, 3, 3)]
    values = {4: (6.0, 0, fake_q(0)), 1: (6.0, 1, fake_q(10)),
              3: (6.0, 1, fake_q(30))}
    kept, counts = lazy_rank(items, lambda index: values[index])
    assert [row[1] for row in kept] == [1, 3]
    assert counts["exact_assignments"] == 3


def check_no_visible_class():
    data = dict(xy=np.array([[10., 20.], [30., 40.], [50., 60.]]),
                kind=np.array([0, 1, 0]), weight=np.array([1., .2, .7]))
    uv = np.full((14, 2), 25.)
    cost = reference_cost_matrix(uv, np.zeros(14, dtype=bool), data)
    score, slots, support = exact_assignment(cost)
    expected = np.mean((20 / 3 - .5) * data["weight"])
    assert np.isclose(score, expected, rtol=0, atol=1e-14)
    assert support == 0
    assert np.array_equal(slots, [-1, -1, -1])
    assert lower_bound(cost) <= score


def check_real_cost():
    from tools.pose_speedup_v05.baseline import DATA, LIBRARY, CONFIG
    observations = DATA / "observations.jsonl"
    with observations.open(encoding="utf-8") as stream:
        observation = json.loads(next(stream))
    data, state = input_points(observation)
    assert state in ("OK", "LOW_INFORMATION")
    anchor = anchors(observation["observed_rois"][0]["roi"])[0]
    core = np.load(LIBRARY / "core.npy", mmap_mode="r")
    cfg = read(CONFIG)
    checked = 0
    guard = SurfaceGuard()
    small_pool = []
    for index in range(0, 128):
        q = to_camera(core[index], anchor, data["K"])
        if not in_distance_domain(q, cfg) or not guard.valid(candidate(q), "B_reference"):
            continue
        uv, _ = project(q, data["K"])
        cost = reference_cost_matrix(uv, visible(q, data["K"], data["image"]), data)
        local_score, slots, support = exact_assignment(cost)
        old_score, old_slots, old_support = assign(q, data)
        assert np.isclose(local_score, old_score, rtol=0, atol=1e-13)
        assert np.array_equal(slots, old_slots)
        assert support == old_support
        assert lower_bound(cost) <= old_score + 1e-13
        checked += 1
        small_pool.append((float(index), index))
    assert checked >= 10
    lazy_kept, counts = select_pool_lazy(small_pool, core, data, anchor, cfg)
    xy = np.load(LIBRARY / "xy.npy", mmap_mode="r")
    mask = np.load(LIBRARY / "mask.npy", mmap_mode="r")
    from modules.v052.geometry_cache import projected_initial
    indices = np.asarray([index for _, index in small_pool])
    cached_uv, cached_visible, cached_fallback = projected_initial(
        xy[indices], mask[indices], anchor, data["K"], data["image"])
    batched_bounds = lower_bounds_batch(cached_uv, cached_visible, data)
    for row, index in enumerate(indices):
        if not cached_fallback[row]:
            exact, _, _ = assign(to_camera(core[index], anchor, data["K"]), data)
            assert batched_bounds[row] <= exact
    batch_kept, batch_counts = select_pool_lazy_vectorized(
        small_pool, core, xy, mask, data, anchor, cfg)
    scored = []
    for _, index in small_pool:
        q = to_camera(core[index], anchor, data["K"])
        score, _, support = assign(q, data)
        if support:
            scored.append((score, index, q))
    scored.sort(key=lambda row: row[:2])
    reference = []
    from modules.v054.lazy_assignment import different_enough
    for row in scored:
        if different_enough(row[2], reference):
            reference.append(row)
            if len(reference) == 16:
                break
    assert [row[1] for row in lazy_kept] == [row[1] for row in reference]
    assert [row[1] for row in batch_kept] == [row[1] for row in reference]
    return dict(costs_checked=checked, small_pool=len(small_pool),
                selected=len(lazy_kept), exact_assignments=counts["exact_assignments"],
                batch_exact_assignments=batch_counts["exact_assignments"])


if __name__ == "__main__":
    check_heap()
    check_no_visible_class()
    print(json.dumps(check_real_cost(), ensure_ascii=False))
