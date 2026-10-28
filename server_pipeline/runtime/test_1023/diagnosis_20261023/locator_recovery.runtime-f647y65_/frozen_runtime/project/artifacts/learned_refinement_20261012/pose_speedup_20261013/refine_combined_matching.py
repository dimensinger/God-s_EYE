"""Independent batched geometry/LM with exact compiled strict matching.

All batching expressions and per-candidate step decisions are copied from the
separately tested geometry-batching variant. Only typed matching calls change.
"""
from pathlib import Path
import sys
import numpy as np
from scipy.spatial.transform import Rotation
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from refine_exact import SCALE, physical_guard
from refine_batch import _increment, _stacked_solve
from refine_batch_geometry import project_jac_batch
from refine_matching import assignment, MatchingContext


def short_lm_batch(qarray, xy_by_candidate, types_by_candidate, Kroi, steps=4,
                   initial=None, *, contexts=None, retained_indices=None,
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
    if contexts is None:
        contexts = [MatchingContext(xy, kinds) for xy, kinds in
                    zip(xy_by_candidate, types_by_candidate)]
    if len(contexts) != count:
        raise ValueError('Matching contexts must match candidates')

    states = [q.copy() for q in qarray]
    assignments = [
        assignment(q, xy, kinds, Kroi, context=context)
        if before is None else before
        for q, xy, kinds, before, context in zip(
            states, xy_by_candidate, types_by_candidate, initial, contexts)
    ]
    damping = [.03] * count
    histories = [[] for _ in range(count)]
    linearizations = [None] * count

    for iteration in range(steps):
        active = [i for i, a in enumerate(assignments) if a['slots'] is not None]
        if not active:
            break
        # Project only changed states together; a rejected state's complete
        # scalar normal equation remains reusable at its new damping value.
        dirty = [i for i in active if linearizations[i] is None]
        projected = [None] * count
        if dirty:
            batched_uv, batched_jacobian = project_jac_batch(
                np.stack([states[i] for i in dirty]), Kroi)
            _increment(stats, 'batched_projection_calls')
            _increment(stats, 'projected_candidates', len(dirty))
            for local_index, i in enumerate(dirty):
                projected[i] = (batched_uv[local_index],
                                batched_jacobian[local_index])
        matrices = []
        right_hand_sides = []
        for i in active:
            a = assignments[i]
            if linearizations[i] is None:
                uv, J = projected[i]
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
            valid = physical_guard(p)
            trial = None
            accepted = False
            if valid:
                trial = assignment(p, xy_by_candidate[i], types_by_candidate[i],
                                   Kroi, perform_strict=False, context=contexts[i])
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
            feasible_slots = contexts[i].strict(a['uv'], a['visible'])
            a['strict'] = feasible_slots is not None
            if feasible_slots is not None:
                a['maxerror'] = float(np.linalg.norm(
                    a['uv'][feasible_slots] - xy_by_candidate[i], axis=1).max())
    return list(zip(states, assignments, histories))
