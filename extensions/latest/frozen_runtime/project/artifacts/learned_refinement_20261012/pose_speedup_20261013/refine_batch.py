"""Three-round scheduling of independent, unchanged physical LM candidates.

Only the independent 8-by-8 solves are stacked. Projection/Jacobian formation,
normal-equation arithmetic, step scaling, SO(3) updates, matching and acceptance
retain their scalar operation order. Rejected candidates keep their own exact
linearization and damping; candidates never share a pose or correspondence.

The historical M4 implementation supplied the stacked-solve scheduling pattern,
not its objective, clipping, stopping rules, validity rules or damping policy.
"""
from pathlib import Path
import sys

import numpy as np
from scipy.spatial.transform import Rotation

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from refine_exact import (
    SCALE, assignment, physical_guard, project_jac, solver,
)


def _increment(stats, key, amount=1):
    if stats is not None:
        stats[key] = stats.get(key, 0) + amount


def _stacked_solve(matrices, right_hand_sides, stats=None):
    """Solve one independent system per row, preserving singular failures.

    A singleton RHS column is explicit for NumPy 2's stacked-solve semantics.
    Unlike M4, no non-finite filter or failed-candidate rejection is added. If a
    batch is singular, ordered scalar solves reproduce the original exception
    rather than quietly changing the set of candidates that reach the output.
    """
    matrices = np.stack(matrices)
    right_hand_sides = np.stack(right_hand_sides)
    _increment(stats, 'stacked_solve_calls')
    try:
        result = np.linalg.solve(matrices, right_hand_sides[..., None])[..., 0]
    except np.linalg.LinAlgError:
        _increment(stats, 'stacked_solve_fallbacks')
        result = np.stack([
            np.linalg.solve(matrix, rhs)
            for matrix, rhs in zip(matrices, right_hand_sides)
        ])
    _increment(stats, 'linear_solves', len(matrices))
    return result


def short_lm_batch(qarray, xy_by_candidate, types_by_candidate, Kroi, steps=4,
                   initial=None, *, cache=None, retained_indices=None,
                   stats=None, trace=None):
    """Return ordered ``(q, assignment, history)`` tuples for separate problems.

    ``xy_by_candidate`` and ``types_by_candidate`` are sequences, permitting a
    different retained observation count/mask for every candidate. ``initial``
    and ``retained_indices`` are optional sequences in the identical seed order.
    The pipeline passes ``steps=3`` and retains its original network batch.

    Optional counters and detailed ``trace`` records stay outside the public
    prediction output. Trace records are allocated only when a list is supplied.
    """
    count = len(qarray)
    if len(xy_by_candidate) != count or len(types_by_candidate) != count:
        raise ValueError('Each candidate requires its own observations and types')
    if initial is None:
        initial = [None] * count
    if retained_indices is None:
        retained_indices = [None] * count
    if len(initial) != count or len(retained_indices) != count:
        raise ValueError('Initial assignments and retained masks must match seeds')
    if stats is None and cache is not None:
        stats = cache.counts

    states = [q.copy() for q in qarray]
    assignments = [
        assignment(q, xy, kinds, Kroi, cache=cache, retained_indices=retained)
        if before is None else before
        for q, xy, kinds, retained, before in zip(
            states, xy_by_candidate, types_by_candidate, retained_indices, initial)
    ]
    damping = [.03] * count
    histories = [[] for _ in range(count)]
    linearizations = [None] * count

    for iteration in range(steps):
        active = [i for i, a in enumerate(assignments) if a['slots'] is not None]
        if not active:
            break
        matrices = []
        right_hand_sides = []
        for i in active:
            a = assignments[i]
            if linearizations[i] is None:
                uv, J = project_jac(states[i], Kroi)
                r = (uv[a['slots']] - xy_by_candidate[i]).reshape(-1)
                jj = J[a['slots']].reshape(-1, 8) * SCALE
                gram = jj.T @ jj
                diagonal = np.diag(np.maximum(np.diag(gram), 1))
                # Preserve the baseline unary-minus-before-matmul expression.
                rhs = -jj.T @ r
                linearizations[i] = (gram, diagonal, rhs)
                _increment(stats, 'linearizations')
                _increment(stats, 'gram_evaluations')
            else:
                _increment(stats, 'linearization_reuses')
            gram, diagonal, rhs = linearizations[i]
            matrices.append(gram + damping[i] * diagonal)
            right_hand_sides.append(rhs)

        directions = _stacked_solve(matrices, right_hand_sides, stats)
        for local_index, i in enumerate(active):
            q = states[i]
            a = assignments[i]
            lam = damping[i]
            d = directions[local_index]
            d *= min(1., 1. / max(np.linalg.norm(d), 1e-12))
            d *= SCALE
            p = q.copy()
            p[:3] = (Rotation.from_rotvec(d[:3]) *
                     Rotation.from_rotvec(q[:3])).as_rotvec()
            p[3:6] += d[3:6]
            p[6:] = np.clip(p[6:] + d[6:], 0, np.pi / 2)
            valid = physical_guard(p, cache=cache)
            trial = None
            accepted = False
            if valid:
                trial = assignment(p, xy_by_candidate[i], types_by_candidate[i],
                                   Kroi, perform_strict=False, cache=cache,
                                   retained_indices=retained_indices[i])
                if trial['cost'] < a['cost']:
                    states[i] = p
                    assignments[i] = trial
                    damping[i] = max(lam / 3, 1e-6)
                    linearizations[i] = None
                    accepted = True
            if accepted:
                _increment(stats, 'accepted_lm_steps')
            else:
                damping[i] = lam * 5
                _increment(stats, 'rejected_lm_steps')
            histories[i].append(accepted)
            if trace is not None:
                trace.append(dict(
                    candidate_index=i, iteration=iteration,
                    q_before=q.copy(), q_trial=p.copy(), q_after=states[i].copy(),
                    slots_before=a['slots'].copy(),
                    slots_trial=(None if trial is None or trial['slots'] is None
                                 else trial['slots'].copy()),
                    retained_indices=(None if retained_indices[i] is None else
                                      np.asarray(retained_indices[i]).copy()),
                    cost_before=a['cost'],
                    cost_trial=None if trial is None else trial['cost'],
                    damping_before=lam, damping_after=damping[i],
                    physical_guard=bool(valid), accepted=accepted,
                ))

    # Complete strict matching once per final candidate, including a zero-step
    # call, just as the scalar implementation does after leaving its loop.
    for i, a in enumerate(assignments):
        if a['strict'] is None:
            if cache is None:
                feasible_slots = solver.match(a['uv'], a['visible'],
                                              xy_by_candidate[i],
                                              types_by_candidate[i], eps=5)
                a['strict'] = feasible_slots is not None
                if feasible_slots is not None:
                    a['maxerror'] = float(np.linalg.norm(
                        a['uv'][feasible_slots] - xy_by_candidate[i], axis=1).max())
            else:
                a.update(assignment(states[i], xy_by_candidate[i],
                                    types_by_candidate[i], Kroi, cache=cache,
                                    retained_indices=retained_indices[i]))
    return list(zip(states, assignments, histories))
