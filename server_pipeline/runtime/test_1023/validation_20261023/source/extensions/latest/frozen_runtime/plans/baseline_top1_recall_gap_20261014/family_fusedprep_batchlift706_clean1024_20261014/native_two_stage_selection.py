"""STATIC ONLY: resumable fixed-budget full/single-dummy controller.

Root13:43 contract: exactly one zero-penalty dummy, retained MSE only.
Pure control over a preconstructed immutable hypothesis pool. No query, model,
GT, or I/O. The actual math callbacks are injected and source-bound separately.
"""
import heapq
import math
from collections import Counter

EXACT_TOTAL = 64
FIT_TOTAL = 16
FIRST_EXACT = 32
FIRST_FITS = 8
DUMMY_EXACTLY_ONE = True


def hyp_key(h):
    return (int(h['family']), int(h['member']), int(h['triangle']), int(h['entry']))


def request_key(c):
    return (int(c['member']), c['excluded_observation_index'],
            float(c['scale']), tuple(map(float, c['translation'])))


from native_pool_heap import NativeSearch as ResumableFixedSearch


def family_fill(candidates, count, occupancy, already_keys):
    """Per-batch original two-round family ordering; failed prior fits do not occupy it."""
    best = {}
    for c in candidates:
        if request_key(c) in already_keys:
            continue
        key = (float(c['exact_score']), int(c['triangle']), int(c['entry']), int(c['hypothesis_index']))
        member = int(c['member'])
        if member not in best or key < best[member][0]:
            best[member] = (key, c)
    groups = {}
    for _, c in best.values():
        groups.setdefault(int(c['family']), []).append(c)
    for f in groups:
        groups[f].sort(key=lambda c: (float(c['exact_score']), int(c['member']),
                                      int(c['triangle']), int(c['entry'])))
    order = sorted(groups, key=lambda f: (float(groups[f][0]['exact_score']), f))
    used = Counter(occupancy)
    pos = {f: 0 for f in groups}
    result = []
    for target_occupancy in (1, 2):
        for f in order:
            if len(result) >= count:
                return result
            if used[f] >= target_occupancy or pos[f] >= len(groups[f]):
                continue
            c = groups[f][pos[f]]
            pos[f] += 1
            result.append(c)
            used[f] += 1
    return result


def choose_with_evaluated_fallback(search, count, occupancy, tried):
    """Confirmed choices remain first; already-scored approximate fill is allowed."""
    prefix = family_fill(search.confirmed, count, occupancy, tried)
    after = Counter(occupancy)
    keys = set(tried)
    used_members = set()
    for c in prefix:
        after[int(c['family'])] += 1
        keys.add(request_key(c))
        used_members.add(int(c['member']))
    remaining = [c for c in search.evaluated if int(c['member']) not in used_members]
    extra = family_fill(remaining, count-len(prefix), after, keys)
    return prefix+extra, dict(confirmed_count=len(prefix), already_evaluated_fallback_count=len(extra),
                            approximate=bool(extra) or not search.last_status.get('fixed_score_prefix_certified',False))


def run_two_stage(full_hypotheses, dummy_hypotheses_factory, exact_full,
                  exact_dummy, fit_many, observation_count):
    """Callbacks fit original retained-only requests and return original row tuple.

    Each exact callback returns score, slots, excluded_observation_index,
    retained_observation_indices. fit_many accepts original (m,e,s,t) tuples.
    dummy_hypotheses_factory does no index query and uses the same admitted pool.
    """
    n = int(observation_count)
    assert n >= 4
    full = ResumableFixedSearch(full_hypotheses, exact_full, 'full')
    dummy = None
    try:
        requests, outcomes, accepted, stages = [], [], [], []
        occupancy = Counter()
        tried = set()

        def fit_batch(search, cap, name):
            chosen, selection = choose_with_evaluated_fallback(search, cap, {}, tried)
            assert len(chosen) <= cap
            tuples = [(int(c['member']), c['excluded_observation_index'], float(c['scale']),
                       c['translation']) for c in chosen]
            result = fit_many(tuples)
            assert len(result) == len(chosen)
            good = 0
            for c, answer in zip(chosen, result):
                key = request_key(c)
                assert key not in tried
                tried.add(key)
                occupancy[int(c['family'])] += 1
                request_index = len(requests)
                requests.append(dict(c, request_index=request_index))
                outcomes.append(answer)
                if answer is not None:
                    mse, member, scale, translation, maxerr, slots, keep = answer
                    expected = list(c['retained_observation_indices'])
                    assert list(map(int, keep)) == expected and int(member) == int(c['member'])
                    excluded = c['excluded_observation_index']
                    assert expected == [i for i in range(n) if i != excluded] and len(expected) >= 4
                    assert len(slots) == len(expected) and len(set(map(int, slots))) == len(expected)
                    assert maxerr <= 20.0
                    good += 1
                    if search.phase == 'single_dummy':
                        assert excluded is not None and len(expected) == n-1
                    accepted.append(dict(request_index=request_index, candidate=c, original_fit=answer,
                                         rank_score=float(mse)))
            stages.append(dict(name=name, search=dict(search.last_status), selection=selection,
                               requests=len(chosen), accepted=good))
            return good

        full.advance(FIRST_EXACT, FIRST_FITS)
        first_passed = fit_batch(full, FIRST_FITS, 'full_first')
        if first_passed or n < 5:
            full.advance(EXACT_TOTAL, FIT_TOTAL)
            fit_batch(full, FIT_TOTAL-len(requests), 'full_remaining')
            exact_count = len(full.evaluated)
            dummy = None
        else:
            # Factory uses all bounded same-pool rows, including full-cardinality failures.
            dummy = ResumableFixedSearch(dummy_hypotheses_factory(), exact_dummy, 'single_dummy')
            remaining_exact = EXACT_TOTAL-len(full.evaluated)
            dummy.advance(remaining_exact, max(1,FIT_TOTAL-len(requests)))
            fit_batch(dummy, FIT_TOTAL-len(requests), 'single_dummy_remaining')
            exact_count = len(full.evaluated)+len(dummy.evaluated)
        assert exact_count <= EXACT_TOTAL and len(requests) <= FIT_TOTAL
        return dict(requests=requests, fit_results=outcomes, accepted=accepted, stages=stages,
                    exact_hypotheses=exact_count, complete_fits=len(requests),
                    full_evaluations=full.evaluated,
                    dummy_evaluations=[] if dummy is None else dummy.evaluated,
                    first_full_fit_passed=bool(first_passed),
                    shared_dummy_triggered=dummy is not None,
                    request_family_cap_global=None,
                    final_accepted_supplemental_seed_family_cap=2,
                    dummy_exactly_one=True,
                    certified_global_optimum=False)
    finally:
        full.close()
        if dummy is not None:
            dummy.close()
