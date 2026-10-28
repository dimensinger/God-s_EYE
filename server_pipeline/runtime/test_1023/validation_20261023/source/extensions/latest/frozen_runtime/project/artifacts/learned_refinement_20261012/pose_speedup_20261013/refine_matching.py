"""Exact typed matching with unchanged NumPy costs and SciPy tie behavior.

Only strict feasibility's Python traversal is compiled. Its stable edge-count
order, ascending columns, shared visited-column set, and recursive ownership
semantics are retained by an explicit small stack. No fastmath or approximate
assignment is used. The observation context belongs to one retained candidate.
"""
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial.transform import Rotation

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]
from refine_exact import SCALE, project_jac, physical_guard, _count
from model import geom, q_project, q_visible
from numba import njit

TYPE_MASKS = (np.arange(14) < 8, np.arange(14) >= 8)


@njit(cache=True, fastmath=False)
def _strict_columns(cost, threshold):
    """Return exactly the baseline augmenting-path matching on this cost block."""
    n, m = cost.shape
    counts = np.zeros(n, np.int64)
    edges = np.zeros((n, m), np.bool_)
    for i in range(n):
        for j in range(m):
            if cost[i, j] <= threshold:
                edges[i, j] = True
                counts[i] += 1
    order = np.arange(n)
    # Stable insertion sort is explicit; equal counts retain original row order.
    for k in range(1, n):
        row = order[k]
        at = k - 1
        while at >= 0 and counts[row] < counts[order[at]]:
            order[at + 1] = order[at]
            at -= 1
        order[at + 1] = row

    owner = np.full(m, -1, np.int64)
    result = np.full(n, -1, np.int64)
    rows = np.empty(n + 1, np.int64)
    next_column = np.empty(n + 1, np.int64)
    selected_column = np.empty(n + 1, np.int64)
    for order_index in range(n):
        seen = np.zeros(m, np.bool_)
        depth = 0
        rows[0] = order[order_index]
        next_column[0] = 0
        found = False
        while depth >= 0:
            row = rows[depth]
            column = next_column[depth]
            while column < m and (not edges[row, column] or seen[column]):
                column += 1
            if column == m:
                # Recursive child failed; the parent's iterator resumes after
                # its previously selected column, retaining the same seen set.
                depth -= 1
                continue
            next_column[depth] = column + 1
            seen[column] = True
            if owner[column] == -1:
                owner[column] = row
                # Unwind the successful recursion, assigning each parent edge.
                while depth > 0:
                    depth -= 1
                    owner[selected_column[depth]] = rows[depth]
                found = True
                break
            selected_column[depth] = column
            depth += 1
            rows[depth] = owner[column]
            next_column[depth] = 0
        if not found:
            return result, False
    for column in range(m):
        if owner[column] >= 0:
            result[owner[column]] = column
    return result, True


class MatchingContext:
    """Immutable-by-use observations and row indices for one retained subset.

    This context is internal to one infer call. The pipeline never modifies its
    observations/types and does not share it with other candidate subsets.
    Projection/visibility results are always recomputed at each new trial.
    """

    def __init__(self, xy, types):
        self.xy = xy
        self.types = types
        self.observation_ids = tuple(np.where(types == kind)[0] for kind in (0, 1))

    def minimum_cost(self, uv, visible):
        slots = np.full(len(self.xy), -1, int)
        groups = []
        for kind in (0, 1):
            oi = self.observation_ids[kind]
            ci = np.where(visible & TYPE_MASKS[kind])[0]
            if len(oi) > len(ci):
                return None, None
            if not len(oi):
                continue
            # Keep this exact expression and SciPy call unchanged from solver.py.
            cost = ((self.xy[oi, None, :] - uv[None, ci, :]) ** 2).sum(2)
            row, col = linear_sum_assignment(cost)
            slots[oi[row]] = ci[col]
            groups.append((oi, ci, cost))
        return slots, groups

    def strict(self, uv, visible, eps=5, groups=None):
        slots = np.full(len(self.xy), -1, int)
        threshold = eps * eps + 1e-12
        if groups is None:
            # Process types in original order, preserving early infeasibility.
            for kind in (0, 1):
                oi = self.observation_ids[kind]
                ci = np.where(visible & TYPE_MASKS[kind])[0]
                if len(oi) > len(ci):
                    return None
                if not len(oi):
                    continue
                cost = ((self.xy[oi, None, :] - uv[None, ci, :]) ** 2).sum(2)
                columns, feasible = _strict_columns(cost, threshold)
                if not feasible:
                    return None
                slots[oi] = ci[columns]
        else:
            # The minimum-cost pass has already checked typed cardinalities.
            for oi, ci, cost in groups:
                columns, feasible = _strict_columns(cost, threshold)
                if not feasible:
                    return None
                slots[oi] = ci[columns]
        return slots


def assignment(q, xy, types, Kroi, perform_strict=True, *, context=None):
    context = MatchingContext(xy, types) if context is None else context
    uv = q_project(q, Kroi)
    vm = q_visible(q, geom.K)
    slots, groups = context.minimum_cost(uv, vm)
    if slots is None:
        return dict(cost=float('inf'), uv=uv, visible=vm, slots=None, strict=False)
    residual = uv[slots] - xy
    feasible_slots = context.strict(uv, vm, groups=groups) if perform_strict else None
    strict = (feasible_slots is not None) if perform_strict else None
    reported_residual = (uv[feasible_slots] - xy) if feasible_slots is not None else residual
    return dict(cost=float((residual * residual).mean()), uv=uv, visible=vm,
                slots=slots, strict=strict,
                maxerror=float(np.linalg.norm(reported_residual, axis=1).max()))


def short_lm(q, xy, types, Kroi, steps=4, initial=None, *, context=None, stats=None):
    context = MatchingContext(xy, types) if context is None else context
    q = q.copy()
    a = assignment(q, xy, types, Kroi, context=context) if initial is None else initial
    lam = .03
    history = []
    needs_linearization = True
    for _ in range(steps):
        if a['slots'] is None:
            break
        if needs_linearization:
            uv, J = project_jac(q, Kroi)
            r = (uv[a['slots']] - xy).reshape(-1)
            jj = J[a['slots']].reshape(-1, 8) * SCALE
            gram = jj.T @ jj
            diagonal = np.diag(np.maximum(np.diag(gram), 1))
            rhs = -jj.T @ r
            needs_linearization = False
            _count(stats, 'linearizations')
            _count(stats, 'gram_evaluations')
        else:
            _count(stats, 'linearization_reuses')
        d = np.linalg.solve(gram + lam * diagonal, rhs)
        _count(stats, 'linear_solves')
        d *= min(1., 1. / max(np.linalg.norm(d), 1e-12))
        d *= SCALE
        p = q.copy()
        p[:3] = (Rotation.from_rotvec(d[:3]) *
                 Rotation.from_rotvec(q[:3])).as_rotvec()
        p[3:6] += d[3:6]
        p[6:] = np.clip(p[6:] + d[6:], 0, np.pi / 2)
        if physical_guard(p):
            b = assignment(p, xy, types, Kroi, perform_strict=False, context=context)
            if b['cost'] < a['cost']:
                q = p
                a = b
                lam = max(lam / 3, 1e-6)
                history.append(True)
                needs_linearization = True
                _count(stats, 'accepted_lm_steps')
                continue
        lam *= 5
        history.append(False)
        _count(stats, 'rejected_lm_steps')
    if a['strict'] is None:
        feasible_slots = context.strict(a['uv'], a['visible'])
        a['strict'] = feasible_slots is not None
        if feasible_slots is not None:
            a['maxerror'] = float(np.linalg.norm(a['uv'][feasible_slots] - xy,
                                                axis=1).max())
    return q, a, history
