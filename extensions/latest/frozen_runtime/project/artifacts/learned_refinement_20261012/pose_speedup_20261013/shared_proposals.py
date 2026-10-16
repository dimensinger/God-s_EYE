"""Exact proposal reuse for the existing compact and single-outlier branches.

Only deterministic primitives are shared. Each caller replays its own original
triangle order, stable ranking, exclusions, fit budget and physical lift rules.
Nothing in this module reads labels or adds observations/candidates. Numerical
expressions intentionally retain the original reduction and operation order.
"""
import sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent / 'alignment_rescue_20261013'), str(HERE.parent)]
from rescue import AlignmentRescue, descriptors


def _readonly(array):
    array.setflags(write=False)
    return array


class ImmutableMemberArrays:
    """Lazily memoize immutable padded library points, never frame information.

    The retrieval library is immutable for an engine's lifetime. The number of
    records is therefore bounded by that engine's reference-member population.
    Original unpadded member arrays and the retrieval cache are left untouched.
    """
    def __init__(self, base):
        self.base = base
        self.items = {}
        self.hits = 0
        self.misses = 0

    def get(self, member):
        member = int(member)
        record = self.items.get(member)
        if record is None:
            xy, ty = self.base.member_points(member)
            points = np.zeros((10, 2))
            types = np.full(10, -1)
            points[:len(xy)] = xy
            types[:len(ty)] = ty
            record = (_readonly(points), _readonly(types))
            self.items[member] = record
            self.misses += 1
        else:
            self.hits += 1
        return record

    def batch(self, members):
        records = [self.get(member) for member in members]
        return (np.stack([record[0] for record in records]),
                np.stack([record[1] for record in records]))


class FramePrimitives:
    """One observation frame, with exact triangle/query/anchor primitive keys."""
    def __init__(self, rescue, obs, types):
        self.rescue = rescue
        # Own snapshots so a caller mutating an input cannot leave a stale key.
        self.obs = _readonly(np.array(obs, copy=True))
        self.types = _readonly(np.array(types, copy=True))
        self.descriptor_values = tuple(v[0] for v in descriptors(
            self.obs[None], self.types[None]))
        self.queries = {}
        self.pair_rows = {}
        self.values = None
        self.trace = [] if rescue.capture_shared_trace else None
        self.counts = dict(descriptor_evaluations=1, descriptor_requests=0,
                           tree_query_calls=0, tree_query_rows=0,
                           tree_query_rows_reused=0, anchor_rows=0,
                           anchor_rows_reused=0)

    def matches(self, obs, types):
        return (self.obs.dtype == obs.dtype and self.types.dtype == types.dtype
                and np.array_equal(self.obs, obs)
                and np.array_equal(self.types, types))

    def descriptors(self):
        self.counts['descriptor_requests'] += 1
        return self.descriptor_values

    def query(self, selected, neighbors):
        """Reuse rows but flatten in the caller's original type/triangle order."""
        d, code, anchor, length, quality = self.descriptor_values
        entries, triangles, distances = [], [], []
        for kind in range(8):
            ii = selected[code[selected] == kind]
            if not len(ii) or not len(self.rescue.ids[kind]):
                continue
            keys = [(kind, int(neighbors), int(i)) for i in ii]
            missing = [int(i) for i, key in zip(ii, keys) if key not in self.queries]
            self.counts['tree_query_rows_reused'] += len(ii) - len(missing)
            if missing:
                missing = np.asarray(missing)
                distance, nn = self.rescue.trees[kind].query(
                    d[missing], k=neighbors, workers=1)
                distance = np.asarray(distance).reshape(len(missing), -1)
                nn = np.asarray(nn).reshape(len(missing), -1)
                for index, triangle in enumerate(missing):
                    valid = np.isfinite(distance[index])
                    self.queries[(kind, int(neighbors), int(triangle))] = (
                        self.rescue.ids[kind][nn[index, valid]], distance[index, valid])
                self.counts['tree_query_calls'] += 1
                self.counts['tree_query_rows'] += len(missing)
            for triangle, key in zip(ii, keys):
                entry, distance = self.queries[key]
                entries.extend(entry)
                distances.extend(distance)
                triangles.extend([int(triangle)] * len(entry))
        result = (np.asarray(entries, dtype=int), np.asarray(triangles, dtype=int),
                  np.asarray(distances))
        if self.trace is not None:
            self.trace.append(dict(selected=selected.copy(), neighbors=neighbors,
                                   entries=result[0].copy(), triangles=result[1].copy(),
                                   distances=result[2].copy()))
        return result

    def anchor_residuals(self, entries, triangles):
        """Exact per-entry scale, translation and nearest typed error arrays.

        The observation-triangle/database-entry identity is the complete key;
        library anchors and observation values are fixed within this object.
        First-axis regrouping does not change any within-row arithmetic.
        """
        rows, new_entries, new_triangles = [], [], []
        for entry, triangle in zip(entries, triangles):
            key = (int(triangle), int(entry))
            row = self.pair_rows.get(key)
            if row is None:
                row = len(self.pair_rows)
                self.pair_rows[key] = row
                new_entries.append(int(entry))
                new_triangles.append(int(triangle))
            else:
                self.counts['anchor_rows_reused'] += 1
            rows.append(row)
        if new_entries:
            selected = np.asarray(new_entries)
            triples = self.descriptor_values[2][np.asarray(new_triangles)]
            members = self.rescue.data['members'][selected]
            points, ptypes = self.rescue.member_arrays.batch(members)
            a = points[np.arange(len(selected))[:, None], self.rescue.data['anchors'][selected]]
            b = self.obs[triples]
            am = a.mean(1)
            bm = b.mean(1)
            aa = a - am[:, None]
            ss = np.sum(aa * (b - bm[:, None]), axis=(1, 2)) / np.maximum(
                np.sum(aa * aa, axis=(1, 2)), 1e-12)
            tt = bm - ss[:, None] * am
            error = ((self.obs[None, :, None] -
                      (ss[:, None, None] * points + tt[:, None])[:, None]) ** 2).sum(-1)
            error = np.where(self.types[None, :, None] == ptypes[:, None], error, np.inf).min(-1)
            added = (ss, tt, error, ptypes)
            self.values = added if self.values is None else tuple(
                np.concatenate([old, new]) for old, new in zip(self.values, added))
            self.counts['anchor_rows'] += len(selected)
        rows = np.asarray(rows, dtype=int)
        result = tuple(value[rows] for value in self.values)
        if self.trace is not None:
            self.trace[-1]['primitive_arrays'] = tuple(value.copy() for value in result)
        return result


class SharedAlignmentRescue(AlignmentRescue):
    """Keep the original compact coherent-fit/lift implementation inherited."""
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._initialize_shared()

    def _initialize_shared(self):
        self.member_arrays = ImmutableMemberArrays(self.base)
        self.frame = None
        self._cache_before = (0, 0)
        self.last_shared_counts = {}
        self.capture_shared_trace = False
        self.last_shared_trace = None

    @classmethod
    def from_existing(cls, rescue):
        if isinstance(rescue, cls):
            return rescue
        instance = cls.__new__(cls)
        instance.__dict__.update(rescue.__dict__)
        instance._initialize_shared()
        return instance

    def begin_frame(self):
        self.frame = None
        self._cache_before = (self.member_arrays.hits, self.member_arrays.misses)

    def end_frame(self):
        counts = dict(self.frame.counts) if self.frame is not None else {}
        counts.update(member_array_hits=self.member_arrays.hits - self._cache_before[0],
                      member_array_misses=self.member_arrays.misses - self._cache_before[1],
                      member_array_records=len(self.member_arrays.items))
        self.last_shared_counts = counts
        self.last_shared_trace = self.frame.trace if self.frame is not None else None
        self.frame = None
        return counts

    def frame_for(self, obs, types):
        if self.frame is None or not self.frame.matches(obs, types):
            self.frame = FramePrimitives(self, obs, types)
        return self.frame

    def proposals(self, obs, types):
        frame = self.frame_for(obs, types)
        d, code, anchor, L, quality = frame.descriptors()
        sel = np.argsort(-quality, kind='stable')[:self.max_triangles]
        sel = sel[L[sel] >= 40]
        out, triangles, distances = frame.query(sel, self.neighbors)
        if not len(out):
            return [], dict(neighbor_entries_returned=0, distinct_members=0,
                            query_triangles_total=len(d), query_triangles_selected=len(sel),
                            index_entries=len(self.data['members']))
        members = self.data['members'][out]
        s, t, error, pointtypes = frame.anchor_residuals(out, triangles)
        score = error.mean(-1)
        center_shift = t + (s[:, None] - 1) * 160
        good = ((s >= self.scale_bounds[0]) & (s <= self.scale_bounds[1]) &
                (np.max(np.abs(center_shift), axis=1) <= self.shift_bound))
        alignment_bounds_excluded = int((~good).sum())
        cardinal_ok = np.all(np.stack([(pointtypes == k).sum(1) >= (types == k).sum()
                                       for k in (0, 1)]), axis=0)
        if self.prune_counts:
            good &= cardinal_ok
        ranked = np.argsort(np.where(good, score, np.inf), kind='stable')
        seeds, seen = [], set()
        for i in ranked:
            if not np.isfinite(score[i]) or not good[i]:
                continue
            m = int(members[i])
            if m in seen:
                continue
            seen.add(m)
            seeds.append((float(score[i]), m, float(s[i]), t[i].copy()))
            if len(seeds) >= self.prefit:
                break
        return seeds, dict(neighbor_entries_returned=len(out), query_triangles_total=len(d),
                           query_triangles_selected=len(sel), index_entries=len(self.data['members']),
                           distinct_members=len(np.unique(members)),
                           proposed_families=len(np.unique(self.base.member_family[members])),
                           bounded_members=len(seen), typed_cardinality_impossible=int((~cardinal_ok).sum()),
                           bounds_excluded=alignment_bounds_excluded,
                           descriptor_distance_max=float(max(distances)))
