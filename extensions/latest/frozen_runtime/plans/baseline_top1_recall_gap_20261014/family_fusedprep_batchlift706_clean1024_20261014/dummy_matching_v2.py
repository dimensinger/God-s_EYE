"""Pure fixed-transform matching over one real member; no I/O or model.

The caller owns scale/shift bounds, pool and evaluation budgets, and downstream
visibility/fit validation. Full scores use the original n; v2 dummy scores use retained n-1.
In v2 a single zero-cost global dummy forces exactly one omitted observation.
Full scores use n; exactly-one-omitted scores use n-1 retained observations.
"""
import math
import numpy as np
from scipy.optimize import linear_sum_assignment

DUMMY_PENALTY = 0.0
MIN_REAL_MATCHES = 4


def _kinds(values, name):
    out = np.asarray(values)
    if out.ndim != 1 or not np.all((out == 0) | (out == 1)):
        raise ValueError(name + ' must be a one-dimensional array of types 0/1')
    return out.astype(np.int64, copy=False)


def _cardinality(kinds, member_counts, allow_dummy):
    counts = np.asarray(member_counts)
    if counts.shape != (2,) or not np.all(np.isfinite(counts)) or np.any(counts < 0) or not np.all(counts == np.floor(counts)):
        raise ValueError('member_counts must contain two nonnegative integers')
    counts = counts.astype(np.int64, copy=False)
    need = np.bincount(kinds, minlength=2)
    deficit = np.maximum(need-counts, 0)
    cardinality = int(deficit.sum()) <= (1 if allow_dummy else 0)
    enough_observations = len(kinds) >= (MIN_REAL_MATCHES+1 if allow_dummy else MIN_REAL_MATCHES)
    return dict(cardinality=bool(cardinality), cardinality_deficit=deficit.tolist(),
                member_counts=counts.tolist(), observed_counts=need.tolist(),
                original_n=len(kinds), eligible=bool(cardinality and enough_observations),
                rejection_reason=None if cardinality and enough_observations else
                ('too_few_observations' if not enough_observations else 'typed_cardinality'))


def nearest_lower_bound(nearest_squared, kinds, member_counts, *, allow_dummy=False):
    """Bound from already-computed nearest same-type squared distances.

    Repeated real slots are allowed in this cheap bound. One absent type may
    yield one +inf; sort/sum avoids inf-inf. No Hungarian call occurs here.
    """
    kinds = _kinds(kinds, 'kinds')
    d = np.asarray(nearest_squared, dtype=np.float64)
    if d.shape != (len(kinds),) or np.isnan(d).any() or (d < 0).any():
        raise ValueError('nearest_squared must be nonnegative n-vector, allowing +inf')
    out = _cardinality(kinds, member_counts, allow_dummy)
    out.update(score=math.inf, raw_lower_bound=math.inf, lower_bound=math.inf,
               allow_dummy=bool(allow_dummy), hungarian_calls=0)
    if not out['eligible']:
        return out
    if allow_dummy:
        ordered = np.sort(d)
        raw = float(ordered[:-1].sum()/(len(d)-1))
    else:
        raw = float(d.mean())
    if not math.isfinite(raw):
        out.update(eligible=False, rejection_reason='nonfinite_lower_bound')
        return out
    # Same conservative floating-point margin as the frozen full-point selector.
    lower = float(np.nextafter(raw-1e-10*max(1.0, abs(raw)), -np.inf))
    out.update(score=raw, raw_lower_bound=raw, lower_bound=lower,
               score_denominator=len(d)-1 if allow_dummy else len(d))
    return out


def _inputs(obs, kinds, member_xy, member_types, scale, translation):
    obs = np.asarray(obs, dtype=np.float64)
    xy = np.asarray(member_xy, dtype=np.float64)
    kinds = _kinds(kinds, 'kinds')
    types = _kinds(member_types, 'member_types')
    t = np.asarray(translation, dtype=np.float64)
    s = float(scale)
    if obs.shape != (len(kinds), 2) or xy.shape != (len(types), 2) or t.shape != (2,):
        raise ValueError('Expected obs[n,2], member_xy[m,2], and translation[2]')
    if not (np.isfinite(obs).all() and np.isfinite(xy).all() and np.isfinite(t).all() and math.isfinite(s)):
        raise ValueError('Coordinates and common scale/translation must be finite')
    return obs, kinds, xy, types, s, t


def fixed_lower_bound(obs, kinds, member_xy, member_types, scale, translation, *, allow_dummy=False):
    """Convenience scalar wrapper; batch callers should reuse nearest_lower_bound."""
    obs, kinds, xy, types, s, t = _inputs(obs, kinds, member_xy, member_types, scale, translation)
    nearest = np.full(len(obs), np.inf, dtype=np.float64)
    for kind in (0, 1):
        rr = np.flatnonzero(kinds == kind)
        cc = np.flatnonzero(types == kind)
        if len(rr) and len(cc):
            cost = ((obs[rr, None]-(s*xy[cc]+t)[None])**2).sum(2)
            nearest[rr] = cost.min(axis=1)
    return nearest_lower_bound(nearest, kinds, np.bincount(types, minlength=2), allow_dummy=allow_dummy)


def fixed_exact(obs, kinds, member_xy, member_types, scale, translation, *, allow_dummy=False):
    """Fixed-transform injective assignment, EXACTLY one zero-cost SHARED dummy.

    slots has original length n, with -1 only at the omitted observation.
    retained_observation_indices is always in original observation order.
    Infeasible cardinality/minimum count returns eligible=False, score=+inf,
    and zero Hungarian calls; the selector must filter these hypotheses.
    """
    obs, kinds, xy, types, s, t = _inputs(obs, kinds, member_xy, member_types, scale, translation)
    n, m = len(obs), len(xy)
    out = _cardinality(kinds, np.bincount(types, minlength=2), allow_dummy)
    out.update(score=math.inf, exact_score=math.inf, slots=[-1]*n,
               excluded_observation_index=None, retained_observation_indices=[],
               real_match_count=0, allow_dummy=bool(allow_dummy), hungarian_calls=0)
    if not out['eligible']:
        return out
    slots = np.full(n, -1, dtype=np.int64)
    if not allow_dummy:
        # Preserve the original production full matching operation order.
        calls = 0
        for kind in (0, 1):
            rr = np.flatnonzero(kinds == kind)
            cc = np.flatnonzero(types == kind)
            if len(rr):
                cost = ((obs[rr, None]-(s*xy[cc]+t)[None])**2).sum(2)
                a, b = linear_sum_assignment(cost)
                slots[rr[a]] = cc[b]
                calls += 1
        score = float(((obs-(s*xy[slots]+t))**2).sum(1).mean())
        excluded = None
    else:
        # Exactly one dummy column shared across BOTH point types.
        cost = np.full((n, m+1), np.inf, dtype=np.float64)
        real = ((obs[:, None]-(s*xy+t)[None])**2).sum(2)
        same_type = kinds[:, None] == types[None, :]
        cost[:, :m][same_type] = real[same_type]
        cost[:, m] = DUMMY_PENALTY
        a, b = linear_sum_assignment(cost)
        calls = 1
        if len(a) != n or not np.isfinite(cost[a, b]).all():
            raise AssertionError('Cardinality-admitted dummy assignment was not feasible')
        # A free dummy must be used by an optimum unless every selected real
        # cost is exactly zero. In that zero tie, remove original observation0.
        if not np.any(b == m):
            if not np.all(cost[a, b] == 0.0):
                raise AssertionError('Unused free dummy with positive real cost')
            b = b.copy()
            b[np.flatnonzero(a == 0)[0]] = m
        real_match = b < m
        slots[a[real_match]] = b[real_match]
        omitted = a[~real_match]
        if len(omitted) != 1:
            raise AssertionError('Exactly one observation must use the shared dummy')
        excluded = int(omitted[0])
        score = float(cost[a, b].sum()/(n-1))
    keep = np.flatnonzero(slots >= 0)
    if len(keep) < MIN_REAL_MATCHES or len(set(slots[keep].tolist())) != len(keep):
        raise AssertionError('Too few or repeated real matched points')
    if not np.array_equal(types[slots[keep]], kinds[keep]):
        raise AssertionError('Real point type mismatch')
    if keep.tolist() != [i for i in range(n) if i != excluded]:
        raise AssertionError('Excluded index and retained mask disagree')
    if not math.isfinite(score):
        raise ValueError('Nonfinite fixed-transform exact score')
    out.update(score=score, exact_score=score, slots=slots.tolist(),
               excluded_observation_index=excluded, retained_observation_indices=keep.tolist(),
               real_match_count=len(keep), hungarian_calls=calls,
               score_denominator=n-1 if allow_dummy else n,
               required_deletions=1 if allow_dummy else 0)
    return out


def full_exact(obs, kinds, member_xy, member_types, scale, translation):
    return fixed_exact(obs, kinds, member_xy, member_types, scale, translation, allow_dummy=False)


def dummy_exact(obs, kinds, member_xy, member_types, scale, translation):
    return fixed_exact(obs, kinds, member_xy, member_types, scale, translation, allow_dummy=True)
