"""Independent LM with batched rotations and exact allocation-light visibility.

Built on the trial-projection variant, without modifying that candidate or the
validated optimized checkpoint. Only vectorized scipy Rotation construction,
composition and conversion replace repeated scalar Rotation calls. Parameter
step normalization, translation, layer clipping, guards and acceptance stay
candidate-specific with their original arithmetic.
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
from refine_matching import MatchingContext
from refine_visible_trial import assignments_batch
from model import LIMIT


def compose_rotation_batch(delta, rotation):
    """Original left-composed SO(3) update, independently for each array row."""
    delta = np.asarray(delta, dtype=np.float64)
    rotation = np.asarray(rotation, dtype=np.float64)
    if delta.ndim != 2 or delta.shape[1] != 3 or rotation.shape != delta.shape:
        raise ValueError('Expected matching rotation arrays [N,3]')
    if not len(delta):
        return np.empty((0, 3))
    return (Rotation.from_rotvec(delta) *
            Rotation.from_rotvec(rotation)).as_rotvec()


def apply_update_batch(qarray, raw, Kroi):
    """Network pose updates with only SciPy rotations grouped across rows.

    raw*LIMIT has the baseline's NumPy dtype promotion. Each camera projection,
    3-by-3 solve, exponential depth update and layer addition remains scalar and
    is evaluated with exactly the original expression order.
    """
    q = np.asarray(qarray)
    raw = np.asarray(raw)
    if q.ndim != 2 or q.shape[1] != 8 or raw.shape != q.shape:
        raise ValueError('Expected matching pose and network output arrays [N,8]')
    if not len(q):
        return q.copy()
    d = raw * LIMIT
    out = q.copy()
    out[:, :3] = compose_rotation_batch(d[:, :3], q[:, :3])
    for i in range(len(q)):
        center = Kroi @ q[i, 3:6]
        center = center[:2] / center[2]
        center += 320 * d[i, 3:5]
        ray = np.linalg.solve(Kroi, np.r_[center, 1.])
        out[i, 3:6] = ray / ray[2] * (q[i, 5] * np.exp(-d[i, 5]))
        out[i, 6:] = q[i, 6:] + d[i, 6:]
    return out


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
    assignments = list(initial)
    missing = [i for i, before in enumerate(initial) if before is None]
    if missing:
        prepared = assignments_batch(
            [states[i] for i in missing], [xy_by_candidate[i] for i in missing],
            [types_by_candidate[i] for i in missing], Kroi,
            contexts=[contexts[i] for i in missing], stats=stats)
        for i, status in zip(missing, prepared):
            assignments[i] = status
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
        # Keep each scalar step and guard expression in seed order. Only the
        # projection work between guards and matching is scheduled as a batch.
        trial_states = [None] * count
        trial_valid = [False] * count
        valid_ids = []
        for d in directions:
            # Scalar norm, clipping and multiplication order are unchanged.
            d *= min(1., 1. / max(np.linalg.norm(d), 1e-12))
            d *= SCALE
        rotations = compose_rotation_batch(
            directions[:, :3], np.stack([states[i][:3] for i in active]))
        _increment(stats, 'batched_lm_rotation_calls')
        for local_index, i in enumerate(active):
            q = states[i]
            d = directions[local_index]
            p = q.copy()
            p[:3] = rotations[local_index]
            p[3:6] += d[3:6]
            p[6:] = np.clip(p[6:] + d[6:], 0, np.pi / 2)
            valid = physical_guard(p)
            trial_states[i] = p
            trial_valid[i] = valid
            if valid:
                valid_ids.append(i)
        trial_assignments = [None] * count
        if valid_ids:
            prepared = assignments_batch(
                [trial_states[i] for i in valid_ids],
                [xy_by_candidate[i] for i in valid_ids],
                [types_by_candidate[i] for i in valid_ids], Kroi,
                perform_strict=False, contexts=[contexts[i] for i in valid_ids],
                stats=stats)
            for i, status in zip(valid_ids, prepared):
                trial_assignments[i] = status
        for i in active:
            q = states[i]
            a = assignments[i]
            lam = damping[i]
            p = trial_states[i]
            valid = trial_valid[i]
            trial = trial_assignments[i]
            accepted = False
            if valid:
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
