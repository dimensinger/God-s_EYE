"""Isolated exact-state reuse for the unchanged short physical LM algorithm.

No projection from retrieval is assumed interchangeable with this module's
projection path. Caches live for one frame, use exact array representations, and
keep minimum-cost matching separate from strict feasible matching. Public result
dictionaries retain the baseline schema. Numerical work and thresholds are the
same as refine.py; only repeated work at identical inputs is removed.
"""
import sys
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from refine import SCALE, project_jac, solver, guard_q
from model import geom, q_project, q_visible


def _array_key(value):
    """No rounding or float conversion, including signed-zero/dtype identity."""
    array = np.asarray(value)
    return array.dtype.str, array.shape, array.strides, array.tobytes()


def _count(stats, name):
    if stats is not None:
        stats[name] = stats.get(name, 0) + 1


class ExactStateCache:
    """Per-frame cache whose keys include every variable numerical input.

    Observation identity is explicit even when two retained subsets happen to
    have identical coordinates/types. Camera keys are read each time, so an
    in-place camera change cannot accidentally reuse previous geometry.
    """

    def __init__(self):
        self.counts = {}
        self._projected = {}
        self._visible = {}
        self._guarded = {}
        self._assigned = {}

    def physical_guard(self, q):
        _count(self.counts, 'guard_requests')
        key = (_array_key(q), _array_key(geom.K))
        if key in self._guarded:
            _count(self.counts, 'guard_hits')
            return self._guarded[key]
        _count(self.counts, 'guard_evaluations')
        result = guard_q(q, geom.K)
        self._guarded[key] = result
        return result

    def assignment(self, q, xy, types, Kroi, perform_strict=True,
                   retained_indices=None):
        _count(self.counts, 'assignment_requests')
        state_key = _array_key(q)
        projection_key = (state_key, _array_key(Kroi))
        visibility_key = (state_key, _array_key(geom.K))
        key = (projection_key, visibility_key, _array_key(xy),
               _array_key(types), None if retained_indices is None else
               _array_key(retained_indices))
        saved = self._assigned.get(key)
        if saved is None:
            if projection_key in self._projected:
                uv = self._projected[projection_key]
                _count(self.counts, 'projection_hits')
            else:
                uv = q_project(q, Kroi)
                self._projected[projection_key] = uv
                _count(self.counts, 'projection_evaluations')
            if visibility_key in self._visible:
                vm = self._visible[visibility_key]
                _count(self.counts, 'visibility_hits')
            else:
                vm = q_visible(q, geom.K)
                self._visible[visibility_key] = vm
                _count(self.counts, 'visibility_evaluations')
            slots = solver.match(uv, vm, xy, types)
            _count(self.counts, 'matching_evaluations')
            if slots is None:
                result = dict(cost=float('inf'), uv=uv, visible=vm,
                              slots=None, strict=False)
            else:
                residual = uv[slots] - xy
                result = dict(cost=float((residual * residual).mean()), uv=uv,
                              visible=vm, slots=slots, strict=None,
                              maxerror=float(np.linalg.norm(residual, axis=1).max()))
            saved = [result, None]
            self._assigned[key] = saved
        else:
            _count(self.counts, 'assignment_hits')

        # Returning a fresh dictionary preserves strict=False/None semantics and
        # prevents LM's final strict completion from mutating the cached status.
        if not perform_strict or saved[0]['slots'] is None:
            return saved[0].copy()
        if saved[1] is None:
            result = saved[0].copy()
            feasible_slots = solver.match(result['uv'], result['visible'],
                                          xy, types, eps=5)
            _count(self.counts, 'strict_matching_evaluations')
            result['strict'] = feasible_slots is not None
            if feasible_slots is not None:
                residual = result['uv'][feasible_slots] - xy
                result['maxerror'] = float(np.linalg.norm(residual, axis=1).max())
            saved[1] = result
        else:
            _count(self.counts, 'strict_matching_hits')
        return saved[1].copy()


def physical_guard(q, *, cache=None):
    if cache is not None:
        return cache.physical_guard(q)
    return guard_q(q, geom.K)


def assignment(q, xy, types, Kroi, perform_strict=True, *, cache=None,
               retained_indices=None):
    if cache is not None:
        return cache.assignment(q, xy, types, Kroi, perform_strict,
                                retained_indices)
    # Keep this standalone path identical to the original for callers that only
    # want rejected-linearization reuse, without allocating a frame cache.
    uv = q_project(q, Kroi)
    vm = q_visible(q, geom.K)
    slots = solver.match(uv, vm, xy, types)
    if slots is None:
        return dict(cost=float('inf'), uv=uv, visible=vm, slots=None, strict=False)
    residual = uv[slots] - xy
    feasible_slots = solver.match(uv, vm, xy, types, eps=5) if perform_strict else None
    strict = (feasible_slots is not None) if perform_strict else None
    reported_residual = (uv[feasible_slots] - xy) if feasible_slots is not None else residual
    return dict(cost=float((residual * residual).mean()), uv=uv, visible=vm,
                slots=slots, strict=strict,
                maxerror=float(np.linalg.norm(reported_residual, axis=1).max()))


def short_lm(q, xy, types, Kroi, steps=4, initial=None, *, cache=None,
             retained_indices=None, stats=None):
    """Same individual LM steps, retaining a linearization only on rejection."""
    if stats is None and cache is not None:
        stats = cache.counts
    q = q.copy()
    a = (assignment(q, xy, types, Kroi, cache=cache,
                    retained_indices=retained_indices)
         if initial is None else initial)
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
            # The unary minus precedes matmul, exactly as in the baseline.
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
        if physical_guard(p, cache=cache):
            b = assignment(p, xy, types, Kroi, perform_strict=False,
                           cache=cache, retained_indices=retained_indices)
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
        # Finish the actual accepted status, also when initial was supplied by
        # another caller. Never replace its minimum-cost or reported geometry.
        feasible_slots = solver.match(a['uv'], a['visible'], xy, types, eps=5)
        if cache is not None:
            _count(cache.counts, 'strict_matching_evaluations')
        a['strict'] = feasible_slots is not None
        if feasible_slots is not None:
            a['maxerror'] = float(np.linalg.norm(a['uv'][feasible_slots] - xy,
                                                axis=1).max())
    return q, a, history
