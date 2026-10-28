"""Experimental v0.6.5 acceleration of the existing reverse lookup.

Only the accumulation of per-observation nearest visible template points is
compiled. The spatial index, exact rescoring, tie ordering, 4096-item pool,
and all downstream ranking remain those of v0.5. This file is a candidate
for the v0.6.5 agent to audit; it is not a selected pipeline component.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

_VENDOR = Path(__file__).resolve().parents[1] / "module062" / "vendor"
if _VENDOR.is_dir() and str(_VENDOR) not in sys.path:
    sys.path.insert(0, str(_VENDOR))

from numba import njit
from tools.pose_speedup_v05.lookup_v053 import ReverseLookupIndex


@njit(cache=True)
def _nearest_in_cells(indices, point_xy, template_id, point, radius,
                      best, stamps, touched):
    """Find each template's nearest same-type library point in nearby cells."""
    count = 0
    expanded = radius * (1.0 + 1e-12)
    for offset in indices:
        dx = point_xy[offset, 0] - point[0]
        dy = point_xy[offset, 1] - point[1]
        distance = np.sqrt(dx * dx + dy * dy)
        if distance > expanded:
            continue
        template = template_id[offset]
        if stamps[template] == 0:
            stamps[template] = 1
            best[template] = distance
            touched[count] = template
            count += 1
        elif distance < best[template]:
            best[template] = distance
    return count


@njit(cache=True)
def _accumulate_improvement(touched, count, best, improvement, radius, fx,
                            stamps):
    improved = 0
    for j in range(count):
        template = touched[j]
        distance = best[template]
        if distance < radius:
            improvement[template] += 256.0 - (.5 * max(distance * fx / 3.0 - 1.0, 0.0)**2 if distance * fx <= 6.0 else distance * fx / 3.0 - 1.5)
            improved += 1
        stamps[template] = 0
    return improved


class CompiledLookupIndex(ReverseLookupIndex):
    """Same coarse-pool contract as ReverseLookupIndex.query()."""

    def query(self, normalized, kind, fx, quota=4096):
        points = np.asarray(normalized, dtype=np.float64).reshape(-1, 2)
        kind = np.asarray(kind, dtype=np.int32).reshape(-1)
        if (not len(points) or len(points) != len(kind)
                or not np.isfinite(points).all()
                or np.any((kind < 0) | (kind > 1))
                or not np.isfinite(fx) or fx <= 0):
            raise ValueError("Invalid observation query")

        quota = min(int(quota), self.n)
        radius = 40.0 / fx
        improvement = np.zeros(self.n, dtype=np.float64)
        best = np.empty(self.n, dtype=np.float64)
        stamps = np.zeros(self.n, dtype=np.int32)
        touched_ids = np.empty(self.n, dtype=np.int32)
        visited = touched_total = 0

        for point, point_kind in zip(points, kind):
            indices = self._cell_points(point, int(point_kind), radius)
            visited += len(indices)
            count = _nearest_in_cells(
                indices, self.point_xy, self.template_id, point, radius,
                best, stamps, touched_ids)
            touched_total += _accumulate_improvement(
                touched_ids, count, best, improvement, radius, fx, stamps)

        score = 256.0 * len(points) - improvement
        eligible = np.flatnonzero(self.domain)
        if not len(eligible):
            return [], dict(visited_entries=visited,
                            touched_templates=touched_total,
                            default_filled=0, exact_rescored=0)
        quota = min(quota, len(eligible))
        eligible_score = score[eligible]
        if len(eligible) > quota:
            partition = np.argpartition(eligible_score, quota - 1)[:quota]
            cutoff = np.max(eligible_score[partition])
        else:
            cutoff = np.max(eligible_score)
        # The wider inclusion band only adds exact rescoring near a boundary.
        # It cannot improve a wrong score or alter the final exact ordering.
        positives = eligible[(improvement[eligible] > 0)
                             & (eligible_score <= cutoff + 1e-6)]
        if cutoff + 1e-6 >= 256.0 * len(points):
            defaults = eligible[improvement[eligible] == 0][:quota]
            near = np.r_[positives, defaults]
        else:
            near = positives
        if len(near) < quota:
            raise RuntimeError("Index omitted top-quota candidates")
        exact = self._exact_scores(near, points, kind, fx)
        ordering = np.lexsort((near, exact))[:quota]
        ids = near[ordering]
        return ([(float(exact[i]), int(near[i])) for i in ordering],
                dict(visited_entries=visited,
                     touched_templates=touched_total,
                     default_filled=int(np.count_nonzero(improvement[ids] == 0)),
                     exact_rescored=int(len(near))))


@njit(cache=True)
def _cell_binary_search(keys, key):
    lo = 0
    hi = len(keys)
    while lo < hi:
        mid = (lo + hi) // 2
        if keys[mid] < key:
            lo = mid + 1
        else:
            hi = mid
    if lo < len(keys) and keys[lo] == key:
        return lo
    return -1


@njit(cache=True)
def _query_one_point(point, keys, offsets, ends, point_xy, template_id,
                     cell_width, radius, fx, best, stamps, touched,
                     improvement):
    """Walk nearby cells and merge nearest points without a hit list."""
    expanded = radius * (1.0 + 1e-12)
    x_lo = int(np.floor((point[0] - expanded) / cell_width))
    x_hi = int(np.floor((point[0] + expanded) / cell_width))
    y_lo = int(np.floor((point[1] - expanded) / cell_width))
    y_hi = int(np.floor((point[1] + expanded) / cell_width))
    visited = 0
    count = 0
    for x in range(x_lo, x_hi + 1):
        for y in range(y_lo, y_hi + 1):
            # _keys() packs two signed 32-bit coordinates the same way.
            key = np.int64(((x & 0xffffffff) << 32) | (y & 0xffffffff))
            cell = _cell_binary_search(keys, key)
            if cell < 0:
                continue
            for entry in range(offsets[cell], ends[cell]):
                visited += 1
                dx = point_xy[entry, 0] - point[0]
                dy = point_xy[entry, 1] - point[1]
                distance = np.sqrt(dx * dx + dy * dy)
                if distance > expanded:
                    continue
                template = template_id[entry]
                if stamps[template] == 0:
                    stamps[template] = 1
                    best[template] = distance
                    touched[count] = template
                    count += 1
                elif distance < best[template]:
                    best[template] = distance
    improved = _accumulate_improvement(touched, count, best, improvement,
                                       radius, fx, stamps)
    return visited, improved


class FusedLookupIndex(CompiledLookupIndex):
    """Second version: compile cell lookup and hit reduction together."""

    def __init__(self, library, cell_width=20. / 1920.,
                 distance_range=(5., 20.)):
        super().__init__(library, cell_width, distance_range)
        kinds = self.cell_keys['kind']
        split = int(np.searchsorted(kinds, 1))
        self._keys_by_kind = (
            np.ascontiguousarray(self.cell_keys['key'][:split]),
            np.ascontiguousarray(self.cell_keys['key'][split:]),
        )
        self._offsets_by_kind = (
            np.ascontiguousarray(self.offsets[:split]),
            np.ascontiguousarray(self.offsets[split:]),
        )
        self._ends_by_kind = (
            np.ascontiguousarray(self.ends[:split]),
            np.ascontiguousarray(self.ends[split:]),
        )

    def query(self, normalized, kind, fx, quota=4096):
        points = np.asarray(normalized, dtype=np.float64).reshape(-1, 2)
        kind = np.asarray(kind, dtype=np.int32).reshape(-1)
        if (not len(points) or len(points) != len(kind)
                or not np.isfinite(points).all()
                or np.any((kind < 0) | (kind > 1))
                or not np.isfinite(fx) or fx <= 0):
            raise ValueError("Invalid observation query")
        radius = 40.0 / fx
        improvement = np.zeros(self.n, dtype=np.float64)
        best = np.empty(self.n, dtype=np.float64)
        stamps = np.zeros(self.n, dtype=np.int32)
        touched_ids = np.empty(self.n, dtype=np.int32)
        visited = touched_total = 0
        for point, point_kind in zip(points, kind):
            current_kind = int(point_kind)
            seen, improved = _query_one_point(
                point, self._keys_by_kind[current_kind],
                self._offsets_by_kind[current_kind],
                self._ends_by_kind[current_kind], self.point_xy,
                self.template_id, self.cell_width, radius, fx, best,
                stamps, touched_ids, improvement)
            visited += seen
            touched_total += improved
        score = 256.0 * len(points) - improvement
        eligible = np.flatnonzero(self.domain)
        if not len(eligible):
            return [], dict(visited_entries=visited,
                            touched_templates=touched_total,
                            default_filled=0, exact_rescored=0)
        quota = min(int(quota), len(eligible))
        eligible_score = score[eligible]
        if len(eligible) > quota:
            partition = np.argpartition(eligible_score, quota - 1)[:quota]
            cutoff = np.max(eligible_score[partition])
        else:
            cutoff = np.max(eligible_score)
        positives = eligible[(improvement[eligible] > 0)
                             & (eligible_score <= cutoff + 1e-6)]
        if cutoff + 1e-6 >= 256.0 * len(points):
            defaults = eligible[improvement[eligible] == 0][:quota]
            near = np.r_[positives, defaults]
        else:
            near = positives
        if len(near) < quota:
            raise RuntimeError("Index omitted top-quota candidates")
        exact = self._exact_scores(near, points, kind, fx)
        ordering = np.lexsort((near, exact))[:quota]
        ids = near[ordering]
        return ([(float(exact[i]), int(near[i])) for i in ordering],
                dict(visited_entries=visited,
                     touched_templates=touched_total,
                     default_filled=int(np.count_nonzero(improvement[ids] == 0)),
                     exact_rescored=int(len(near))))
