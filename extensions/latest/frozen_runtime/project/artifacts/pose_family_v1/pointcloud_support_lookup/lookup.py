#!/usr/bin/env python3
"""Read-only lookup over undilated float64 family-slot convex hulls.

The grid is an address-only coarse filter, with no geometric dilation. Every
returned edge is checked inside the closed convex hull, then an
augmenting-path matching enforces distinct same-type slots. No GT is used.
"""
from __future__ import annotations
import argparse
import ctypes
import time
import json
from pathlib import Path
from typing import Iterable
import numpy as np


NUMERICAL_FACTOR = 64.0 * np.finfo(np.float64).eps


def point_in_convex_hull(point, vertices) -> bool:
    """Boundary-inclusive CCW polygon predicate, also handling point/segment hulls.

    Tolerances compensate floating-point rounding only. They are not a pixel
    radius, a point-cloud dilation, or a user-controlled distance threshold.
    """
    q = np.asarray(point, dtype=np.float64)
    v = np.asarray(vertices, dtype=np.float64)
    if q.shape != (2,) or not np.isfinite(q).all():
        raise ValueError('Expected one finite 2D point')
    if v.ndim != 2 or v.shape[1] != 2 or len(v) == 0 or not np.isfinite(v).all():
        raise ValueError('Expected nonempty finite convex hull vertices')
    coordinate_slack = NUMERICAL_FACTOR * max(1.0, float(np.abs(v).max()), float(np.abs(q).max()))
    if np.any(q < v.min(axis=0) - coordinate_slack) or np.any(q > v.max(axis=0) + coordinate_slack):
        return False
    if len(v) == 1:
        return bool(np.all(np.abs(q - v[0]) <= coordinate_slack))
    starts = v if len(v) > 2 else v[:1]
    ends = np.roll(v, -1, axis=0) if len(v) > 2 else v[1:]
    edges = ends - starts
    relative = q - starts
    first = edges[:, 0] * relative[:, 1]
    second = edges[:, 1] * relative[:, 0]
    cross = first - second
    cross_slack = NUMERICAL_FACTOR * np.maximum(1.0, np.abs(first) + np.abs(second))
    if len(v) == 2:
        return bool(np.all(np.abs(cross) <= cross_slack))
    return bool(np.all(cross >= -cross_slack))


def maximum_matching(adjacency: Iterable[Iterable[int]]) -> list[int]:
    """Return an observation-to-slot maximum-cardinality matching (-1 unmatched)."""
    edges = [tuple(int(s) for s in row) for row in adjacency]
    owner: dict[int, int] = {}
    matched = [-1] * len(edges)

    def augment(observation: int, seen: set[int]) -> bool:
        for slot in edges[observation]:
            if slot in seen:
                continue
            seen.add(slot)
            if slot not in owner or augment(owner[slot], seen):
                owner[slot] = observation
                matched[observation] = slot
                return True
        return False

    for observation in sorted(range(len(edges)), key=lambda i: len(edges[i])):
        augment(observation, set())
    return matched


def normalize_observations(xy, types):
    xy = np.asarray(xy, dtype=np.float64)
    if xy.size == 0:
        xy = xy.reshape(0, 2)
    types = np.asarray(types)
    if xy.ndim != 2 or xy.shape[1] != 2 or types.shape != (len(xy),):
        raise ValueError('Expected finite xy[m,2] and types[m]')
    if not np.isfinite(xy).all() or not np.isin(types, [1, 2]).all():
        raise ValueError('Coordinates must be finite and types must be 1 or 2')
    return xy, types.astype(np.uint8, copy=False)


class SupportLookup:
    def __init__(self, directory: str | Path = Path(__file__).parent):
        self.directory = Path(directory)
        self.grid = json.loads((self.directory / 'hull_grid.json').read_text())
        self.manifest = json.loads((self.directory / 'artifact_manifest.json').read_text())
        if self.manifest.get('query_status') != 'ACTIVE_UNDILATED_CONVEX_HULL':
            raise RuntimeError('Undilated convex-hull queries are paused until independent verification completes; historical 5px lookup is superseded')
        for name in ['support_xy', 'support_offsets', 'family_slot_offsets',
                     'slot_types', 'slot_family', 'family_typed_slot_counts',
                     'hull_xy', 'hull_offsets', 'hull_cell_offsets', 'hull_cell_slots']:
            setattr(self, name, np.load(self.directory / (name + '.npy'), mmap_mode='r', allow_pickle=False))
        self.family_count = len(self.family_slot_offsets) - 1
        self.slot_count = len(self.support_offsets) - 1

    def cell_key(self, xy, point_type: int) -> int | None:
        q = np.asarray(xy, dtype=np.float64)
        if q.shape != (2,) or not np.isfinite(q).all() or point_type not in (1, 2):
            raise ValueError('Expected one finite 2D point and type 1 or 2')
        h = self.grid['h']
        # Floor is essential for negative coordinates; never clamp an address.
        ix = int(np.floor(q[0] / h)) - self.grid['gx']
        iy = int(np.floor(q[1] / h)) - self.grid['gy']
        if not (0 <= ix < self.grid['nx'] and 0 <= iy < self.grid['ny']):
            return None
        cells = self.grid['nx'] * self.grid['ny']
        return (int(point_type) - 1) * cells + iy * self.grid['nx'] + ix

    def coarse_slots(self, xy, point_type: int, family_id: int | None = None) -> np.ndarray:
        key = self.cell_key(xy, point_type)
        if key is None:
            return np.empty(0, dtype=np.uint32)
        a, b = self.hull_cell_offsets[key:key + 2]
        slots = self.hull_cell_slots[a:b]
        if family_id is not None:
            if not 0 <= family_id < self.family_count:
                raise ValueError('Family ID outside the saved partition')
            lo, hi = self.family_slot_offsets[family_id:family_id + 2]
            slots = slots[np.searchsorted(slots, lo):np.searchsorted(slots, hi)]
        return slots

    def slot_hit(self, xy, slot: int) -> bool:
        if not 0 <= slot < self.slot_count:
            raise ValueError('Slot ID outside the saved supports')
        q = np.asarray(xy, dtype=np.float64)
        if q.shape != (2,) or not np.isfinite(q).all():
            raise ValueError('Expected one finite 2D point')
        a, b = self.hull_offsets[slot:slot + 2]
        return point_in_convex_hull(q, self.hull_xy[a:b])

    def edge_slots(self, xy, point_type: int, family_id: int | None = None) -> np.ndarray:
        slots = self.coarse_slots(xy, point_type, family_id)
        return np.fromiter((int(s) for s in slots if self.slot_hit(xy, int(s))), dtype=np.uint32)

    def family_match(self, family_id: int, xy, types, robust: bool = False) -> dict:
        xy, types = normalize_observations(xy, types)
        if not 0 <= family_id < self.family_count:
            raise ValueError('Family ID outside the saved partition')
        m = len(xy)
        required = max(4, m - 3) if robust else m
        if m < 4:
            return dict(family_id=int(family_id), accepted=False, skipped=True,
                        required=required, matched=0, witness=[])
        edges = [self.edge_slots(q, int(t), family_id).tolist() for q, t in zip(xy, types)]
        witness = maximum_matching(edges)
        matched = sum(s >= 0 for s in witness)
        return dict(family_id=int(family_id), accepted=matched >= required,
                    skipped=False, required=required, matched=matched, witness=witness)

    def query(self, xy, types, robust: bool = False) -> dict:
        """Return every matching family; strict by default, deletion<=3 if robust.

        0--3 observations are skipped under the inherited entry contract. Inputs
        above 10 observations are allowed and carry a warning, never hard-rejected.
        Returned witnesses use global slot IDs, -1 for unmatched observations.
        """
        total_start = time.perf_counter()
        xy, types = normalize_observations(xy, types)
        m = len(xy)
        required = max(4, m - 3) if robust else m
        result = dict(family_ids=[], witnesses=[], proposed=0, required=required,
                      observations=m, robust=bool(robust), skipped=m < 4)
        result['phase_ms'] = dict(index_lookup=0.0, exact_containment=0.0, injectivity=0.0, total=0.0)
        if m > 10:
            result['warning'] = 'More than 10 observations; supported without hard rejection'
        if m < 4:
            result['phase_ms']['total'] = (time.perf_counter() - total_start) * 1000
            return result
        index_start = time.perf_counter()
        coarse = [self.coarse_slots(q, int(t)) for q, t in zip(xy, types)]
        families = [np.unique(self.slot_family[s]) for s in coarse]
        if robust:
            votes: dict[int, int] = {}
            for ids in families:
                for family in ids:
                    f = int(family)
                    votes[f] = votes.get(f, 0) + 1
            candidates = [f for f, count in votes.items() if count >= required]
        else:
            candidates = sorted(set(int(f) for f in min(families, key=len)))
            for ids in sorted(families, key=len):
                candidates = np.intersect1d(candidates, ids, assume_unique=True).tolist()
                if not candidates:
                    result['phase_ms']['index_lookup'] = (time.perf_counter() - index_start) * 1000
                    result['phase_ms']['total'] = (time.perf_counter() - total_start) * 1000
                    return result
        observed_counts = np.bincount(types, minlength=3)[1:3]
        candidates = sorted(f for f in candidates if
                            (int(np.minimum(self.family_typed_slot_counts[f], observed_counts).sum()) >= required))
        result['proposed'] = len(candidates)
        result['phase_ms']['index_lookup'] = (time.perf_counter() - index_start) * 1000
        tests = edges_count = matching_calls = 0
        for family in candidates:
            before = time.perf_counter()
            edges = [self.edge_slots(q, int(t), family).tolist() for q, t in zip(xy, types)]
            edges_count += sum(len(row) for row in edges)
            result['phase_ms']['exact_containment'] += (time.perf_counter() - before) * 1000
            before = time.perf_counter()
            witness = maximum_matching(edges)
            matching_calls += 1
            if sum(s >= 0 for s in witness) >= required:
                result['family_ids'].append(int(family))
                result['witnesses'].append(witness)
            result['phase_ms']['injectivity'] += (time.perf_counter() - before) * 1000
        result['phase_ms']['total'] = (time.perf_counter() - total_start) * 1000
        result['counters'] = dict(accepted_edges=edges_count, matching_calls=matching_calls)

        return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--directory', type=Path, default=Path(__file__).parent)
    parser.add_argument('--observations', type=Path, help='JSON file containing xy and types')
    parser.add_argument('--robust', action='store_true')
    args = parser.parse_args()
    lookup = SupportLookup(args.directory)
    if args.observations:
        case = json.loads(args.observations.read_text())
        print(json.dumps(lookup.query(case['xy'], case['types'], args.robust), indent=2))
    else:
        print(json.dumps(dict(families=lookup.family_count, slots=lookup.slot_count,
                              support_points=len(lookup.support_xy), contract='undilated closed convex hull and typed injective matching'), indent=2))


if __name__ == '__main__':
    main()
