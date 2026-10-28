"""Independent v2: vector columns and original row arithmetic; no selector changes."""
import heapq,time,types
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from packed_members import PackedMemberArrays
from compact_lazy import lazy_confirm_columns
from compiled_residuals import fixed_residuals
from scipy.optimize import linear_sum_assignment
POOL_LIMIT=4096
EXACT_LIMIT=64
FIT_LIMIT=16
def lazy_confirm(hypotheses, exact_fn, limit=EXACT_LIMIT):
    """Certify a fixed-transform score prefix; never use final fitted scores."""
    queue = [(h['lower_bound'], h['family'], h['member'], h['triangle'], h['entry'], 0, j) for j, h in enumerate(hypotheses)]
    heapq.heapify(queue)
    families = {}
    for h in hypotheses:
        families.setdefault(h['family'], set()).add(h['member'])
    need = {f: min(2, len(m)) for f, m in families.items()}
    seen = set()
    confirmed = []
    evaluations = []
    per_family = {}
    certified = False
    reason = None
    while queue:
        priority, family, m, tri, entry, phase, j = heapq.heappop(queue)
        h = hypotheses[j]
        if m in seen:
            continue
        if phase == 0:
            if len(evaluations) >= limit:
                heapq.heappush(queue, (priority, family, m, tri, entry, phase, j))
                reason = 'assignment_budget'
                break
            score, slots = exact_fn(h)
            assert np.isfinite(score) and h['lower_bound'] <= score, (h, score)
            evaluations.append(dict(index=j, member=m, triangle=tri, entry=entry, lower_bound=h['lower_bound'], raw_lower_bound=h['raw_lower_bound'], exact_score=score, slots=slots))
            heapq.heappush(queue, (score, family, m, tri, entry, 1, j))
        else:
            seen.add(m)
            confirmed.append(dict(h, exact_score=priority))
            f = h['family']
            per_family[f] = per_family.get(f, 0) + 1
            if len(per_family) >= FIT_LIMIT or (len(families) < FIT_LIMIT and all((per_family.get(f, 0) >= n for f, n in need.items()))):
                certified = True
                reason = 'fixed_pool_family_selection_certified'
                break
    if not queue:
        certified = True
        reason = 'fixed_pool_exhausted'
    return (confirmed, evaluations, {'selection_certified_within_admitted_fixed_transform_pool': certified, 'reason': reason, 'remaining_heap_items': len(queue), 'minimum_remaining_priority': float(queue[0][0]) if queue else None, 'confirmed_unique_members': len(confirmed), 'confirmed_families': len(per_family), 'exact_assignment_hypotheses': len(evaluations), 'assignment_budget_truncated': not certified})

def select_fixed_pool(index, streams, obs, kinds, base, ns, diagnostics=True):
    n = len(obs)
    admitted = []
    cursor = [0] * len(streams)
    while len(admitted) < POOL_LIMIT:
        added = False
        for z, (tri, stream) in enumerate(streams):
            if cursor[z] >= len(stream):
                continue
            admitted.append((tri, stream[cursor[z]]))
            cursor[z] += 1
            added = True
            if len(admitted) >= POOL_LIMIT:
                break
        if not added:
            break
    visited_count = sum((len(x[1]) for x in streams))
    pool_truncated = len(admitted) < visited_count
    mem = PackedMemberArrays(base)
    fake = SimpleNamespace(data={'members': index.records['member'], 'anchors': index.records['anchors']}, member_arrays=mem, capture_shared_trace=False)
    frame = ns['FramePrimitives'](fake, obs, kinds)
    hyp_columns = {k: [] for k in ("triangle", "entry", "member", "family", "scale", "translation", "raw_lower_bound", "bounded", "cardinality", "lower_bound")}
    pool_columns = {}
    diagnostic_ms = 0.0
    allpool = []
    filters = {'scale_shift': 0, 'cardinality': 0, 'nonfinite': 0}
    tprep = time.perf_counter()
    if admitted:
        pairs = np.asarray(admitted, dtype=np.int64)
        triangles, entries = pairs[:, 0], pairs[:, 1]
        members = np.asarray(index.records['member'][entries])
        families = np.asarray(base.member_family[members])
        anchors = np.asarray(index.records['anchors'][entries])
        scales = np.empty(len(admitted), dtype=np.float64)
        translations = np.empty((len(admitted), 2), dtype=np.float64)
        raws = np.empty(len(admitted), dtype=np.float64)
        boundeds = np.empty(len(admitted), dtype=bool)
        cards = np.empty(len(admitted), dtype=bool)
        for off in range(0, len(admitted), 256):
            stop = min(off + 256, len(admitted))
            points, types = mem.batch(members[off:stop])
            triples = frame.descriptor_values[2][triangles[off:stop]]
            a = points[np.arange(stop-off)[:, None], anchors[off:stop]]
            b = frame.obs[triples]
            am = a.mean(1)
            bm = b.mean(1)
            aa = a - am[:, None]
            sc = np.sum(aa * (b - bm[:, None]), axis=(1, 2)) / np.maximum(
                np.sum(aa * aa, axis=(1, 2)), 1e-12)
            tt = bm - sc[:, None] * am
            err = fixed_residuals(points, types, frame.obs, frame.types, sc, tt)
            sh = tt + (sc[:, None] - 1) * 160
            scales[off:stop] = sc
            translations[off:stop] = tt
            raws[off:stop] = err.mean(1)
            boundeds[off:stop] = (sc >= 0.4) & (sc <= 1.3) & (np.abs(sh).max(1) <= 50)
            cards[off:stop] = np.all(np.stack([(types == k).sum(1) >= (kinds == k).sum() for k in (0, 1)]), axis=0)
        finite = np.isfinite(raws)
        lower_bounds = np.nextafter(raws - 1e-10 * np.maximum(1.0, np.abs(raws)), -np.inf)
        filters['scale_shift'] = int(np.count_nonzero(~boundeds))
        filters['cardinality'] = int(np.count_nonzero(boundeds & ~cards))
        filters['nonfinite'] = int(np.count_nonzero(boundeds & cards & ~finite))
        pool_columns = dict(triangle=triangles, entry=entries, member=members, family=families,
                            scale=scales, translation=translations, raw_lower_bound=raws,
                            bounded=boundeds, cardinality=cards)
        valid = boundeds & cards & finite
        hyp_columns = {k: v[valid].tolist() for k, v in pool_columns.items()}
        hyp_columns['lower_bound'] = lower_bounds[valid].tolist()
        if diagnostics:
            td = time.perf_counter()
            allpool = export_pool(pool_columns)
            diagnostic_ms = (time.perf_counter() - td) * 1000
    prep_ms = (time.perf_counter() - tprep) * 1000
    exact_hungarians = 0

    def exact(h):
        nonlocal exact_hungarians
        xy, ty = base.member_points(h['member'])
        s = h['scale']
        t = np.array(h['translation'])
        slots = np.full(n, -1, dtype=int)
        for kind in (0, 1):
            rr = np.flatnonzero(kinds == kind)
            cc = np.flatnonzero(ty == kind)
            assert len(rr) <= len(cc)
            if len(rr):
                C = ((obs[rr, None] - (s * xy[cc] + t)[None]) ** 2).sum(2)
                a, b = linear_sum_assignment(C)
                slots[rr[a]] = cc[b]
                exact_hungarians += 1
        assert len(set(slots.tolist())) == n and np.array_equal(ty[slots], kinds)
        value = float(((obs - (s * xy[slots] + t)) ** 2).sum(1).mean())
        assert h['raw_lower_bound'] <= value + 1e-09 * max(1, abs(value))
        return (value, slots.tolist())
    tl = time.perf_counter()
    confirmed, evaluated, ls = lazy_confirm_columns(hyp_columns, exact)
    lazy_ms = (time.perf_counter() - tl) * 1000
    choices = ns['family_round_robin']([(h['exact_score'], h['member'], h['scale'], np.array(h['translation']), j) for j, h in enumerate(confirmed)], lambda m: int(base.member_family[m]), 16)
    return dict(choices=choices, allpool=allpool, pool_columns=pool_columns, diagnostic_ms=diagnostic_ms, confirmed=confirmed, evaluated=evaluated, lazy=ls, filters=filters, prep_ms=prep_ms, lazy_ms=lazy_ms, exact_hungarians=exact_hungarians, visited_count=visited_count, pool_truncated=pool_truncated)


def export_pool(columns):
    if not columns:
        return []
    keys = list(columns)
    rows = []
    for values in zip(*(columns[k].tolist() for k in keys)):
        row = dict(zip(keys, values))
        if not np.isfinite(row['raw_lower_bound']):
            row['raw_lower_bound'] = None
        rows.append(row)
    return rows
