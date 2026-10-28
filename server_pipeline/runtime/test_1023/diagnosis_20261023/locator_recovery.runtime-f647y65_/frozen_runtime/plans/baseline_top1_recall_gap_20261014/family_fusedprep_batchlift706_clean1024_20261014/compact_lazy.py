"""Frozen lazy algorithm over column lists; only evaluated/confirmed rows become dicts."""
import heapq
import numpy as np

def row_dict(columns, j):
    return {key: value[j] for key, value in columns.items()}

def lazy_confirm_columns(columns, exact_fn, limit=64):
    family_col, member_col = columns['family'], columns['member']
    queue = [(lb, f, m, tri, entry, 0, j) for j, (lb, f, m, tri, entry) in enumerate(zip(
        columns['lower_bound'], family_col, member_col, columns['triangle'], columns['entry']))]
    heapq.heapify(queue)
    families = {}
    for f, m in zip(family_col, member_col):
        families.setdefault(f, set()).add(m)
    need = {f: min(2, len(m)) for f, m in families.items()}
    seen = set()
    confirmed = []
    evaluations = []
    per_family = {}
    certified = False
    reason = None
    while queue:
        priority, family, m, tri, entry, phase, j = heapq.heappop(queue)
        if m in seen:
            continue
        if phase == 0:
            if len(evaluations) >= limit:
                heapq.heappush(queue, (priority, family, m, tri, entry, phase, j))
                reason = 'assignment_budget'
                break
            h = row_dict(columns, j)
            score, slots = exact_fn(h)
            assert np.isfinite(score) and h['lower_bound'] <= score, (h, score)
            evaluations.append(dict(index=j, member=m, triangle=tri, entry=entry,
                                    lower_bound=h['lower_bound'], raw_lower_bound=h['raw_lower_bound'],
                                    exact_score=score, slots=slots))
            heapq.heappush(queue, (score, family, m, tri, entry, 1, j))
        else:
            seen.add(m)
            confirmed.append(dict(row_dict(columns, j), exact_score=priority))
            f = family
            per_family[f] = per_family.get(f, 0) + 1
            if len(per_family) >= 16 or (len(families) < 16 and all(per_family.get(f, 0) >= n for f, n in need.items())):
                certified = True
                reason = 'fixed_pool_family_selection_certified'
                break
    if not queue:
        certified = True
        reason = 'fixed_pool_exhausted'
    return confirmed, evaluations, dict(selection_certified_within_admitted_fixed_transform_pool=certified,
        reason=reason, remaining_heap_items=len(queue), minimum_remaining_priority=float(queue[0][0]) if queue else None,
        confirmed_unique_members=len(confirmed), confirmed_families=len(per_family),
        exact_assignment_hypotheses=len(evaluations), assignment_budget_truncated=not certified)
