"""Batched assignment preparation with allocation-only exact visibility.

Only projection preparation is grouped. Each candidate keeps the original
scalar rotation/trigonometry, physical guard, visibility, matching, objective,
SO(3) update, damping and strict finalization. The prior checkpoint is untouched.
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
from model import BASE, fast_rotation, geom
from visibility_exact import q_visible


def project_batch(qarray, Kroi):
    """Original q_project operations over candidate-specific float64 poses.

    Scalar fast_rotation and scalar sin/cos avoid alternate numerical kernels.
    Each 14-by-3 point transform and camera transform has the same expression
    tree as q_project. There is no reduction across candidates or shared pose.
    """
    q = np.asarray(qarray, dtype=np.float64)
    Kroi = np.asarray(Kroi, dtype=np.float64)
    if q.ndim != 2 or q.shape[1] != 8 or Kroi.shape != (3, 3):
        raise ValueError('Expected candidate poses [N,8] and camera [3,3]')
    count = len(q)
    if not count:
        return np.empty((0, 14, 2))
    rotations = np.stack([fast_rotation(state[:3]) for state in q])
    points = np.broadcast_to(BASE, (count, 14, 3)).copy()
    for lo, hi, angles in [(0, 4, -q[:, 6]), (4, 8, q[:, 7])]:
        c = np.array([np.cos(angle) for angle in angles])[:, None]
        s = np.array([np.sin(angle) for angle in angles])[:, None]
        x, y = points[:, lo:hi, :2].transpose(2, 0, 1).copy()
        points[:, lo:hi, 0] = c * x - s * y
        points[:, lo:hi, 1] = s * x + c * y
    camera = points @ rotations.transpose(0, 2, 1) + q[:, None, 3:6]
    h = camera @ Kroi.T
    return h[:, :, :2] / h[:, :, 2:]


def assignment_preprojected(q, xy, types, uv, perform_strict=True, *, context=None):
    """Same matching/status expressions with this candidate's supplied projection.

    uv must come from project_batch at the exact q and frame camera. Visibility
    deliberately retains the frozen per-candidate q_visible(q, geom.K) call.
    """
    context = MatchingContext(xy, types) if context is None else context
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


def assignments_batch(qarray, xy_by_candidate, types_by_candidate, Kroi,
                      perform_strict=True, *, contexts=None, stats=None):
    """Project a candidate group, then match each retained subset in input order."""
    count = len(qarray)
    if len(xy_by_candidate) != count or len(types_by_candidate) != count:
        raise ValueError('Each candidate requires its own observations and types')
    if contexts is None:
        contexts = [MatchingContext(xy, kinds) for xy, kinds in
                    zip(xy_by_candidate, types_by_candidate)]
    if len(contexts) != count:
        raise ValueError('Matching contexts must match candidates')
    if not count:
        return []
    uv = project_batch(np.stack(qarray), Kroi)
    _increment(stats, 'batched_assignment_projection_calls')
    _increment(stats, 'assignment_projected_candidates', count)
    return [assignment_preprojected(q, xy, kinds, projected, perform_strict,
                                    context=context)
            for q, xy, kinds, projected, context in zip(
                qarray, xy_by_candidate, types_by_candidate, uv, contexts)]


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
        for local_index, i in enumerate(active):
            q = states[i]
            d = directions[local_index]
            d *= min(1., 1. / max(np.linalg.norm(d), 1e-12))
            d *= SCALE
            p = q.copy()
            p[:3] = (Rotation.from_rotvec(d[:3]) *
                     Rotation.from_rotvec(q[:3])).as_rotvec()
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
