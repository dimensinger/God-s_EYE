"""The v0.5.6 adjustment logic with call-local, explicit components.

Keep this dispatcher separate from the frozen implementation. No module global
is changed while a pose is being solved, so concurrent calls cannot borrow
another experiment's geometry, Jacobian, guard, or optimizer.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import time
import json
from pathlib import Path

import numpy as np

from modules.v055.jacobian import frozen_residual_and_jacobian
from modules.v056.batch_lm import adjusted_damping, damped_steps
from modules.v056.geometry_cache import ExactPoseCache
from tools.pose_speedup_v01.surface_guard import SurfaceGuard
from tools.pose_speedup_v041.coarse import rho as coarse_rho, scale, wide_assign
from tools.pose_speedup_v041.geometry import project, visible
from tools.pose_speedup_v041.refine import (assign, candidate, in_distance_domain,
                                           input_points)
from tools.pose_speedup_v041.residuals import vector_unmatched

DEFAULT_SETTINGS = json.loads((Path(__file__).resolve().parents[2] /
    'research_pose_v05_20260927/modules/v056/batch_solver_config.json').read_text(encoding='utf-8'))


@dataclass(frozen=True)
class Components:
    geometry_factory: Callable = ExactPoseCache
    surface_guard_factory: Callable = SurfaceGuard
    jacobian_fn: Callable = frozen_residual_and_jacobian
    optimizer_fn: Callable | None = None


def _step_scale(q: np.ndarray, parameters: int) -> np.ndarray:
    # Same physical scale used by the original coarse and strict optimizers.
    base = np.r_[[np.radians(20.)] * 3,
                 [max(np.linalg.norm(q[3:6]), 3.) * .15] * 3]
    return base if parameters == 6 else np.r_[base, [np.radians(20.)] * 2]


def _phase_settings(data: dict, cfg: dict, phase: str):
    if phase == 'coarse':
        settings = cfg['coarse']
        unmatched = np.zeros((len(data['xy']), 2), dtype=float)
        unmatched[:, 0] = np.sqrt(2. * coarse_rho(settings['unmatched_roi'],
                                                  settings['sigma_roi']) * data['weight'])
        return (6, settings['outer'], settings['max_nfev'],
                scale(data) * settings['sigma_roi'], unmatched,
                lambda q: wide_assign(q, data, settings))
    if phase == 'strict':
        settings = cfg['refinement']
        return 8, settings['outer'], settings['max_nfev'], 3., vector_unmatched(data['weight']), lambda q: assign(q, data)
    raise ValueError(phase)


def _valid(q: np.ndarray, cfg: dict, guard: SurfaceGuard, reason: str) -> bool:
    return bool(np.isfinite(q).all() and in_distance_domain(q, cfg)
                and guard.valid(candidate(q), reason))


def _frozen_one(q: np.ndarray, data: dict, slots: np.ndarray, delta: np.ndarray,
                unmatched: np.ndarray, sigma: float,
                geometry: ExactPoseCache | None = None,
                jacobian_fn: Callable = frozen_residual_and_jacobian):
    mask = (geometry.get(q)[1] if geometry is not None else
            visible(q, data['K'], data['image']))
    return jacobian_fn(q, data['K'], data['xy'],
                                         data['weight'], slots, delta,
                                         unmatched, sigma, mask)


def _true_frozen_residual(q: np.ndarray, data: dict, slots: np.ndarray,
                          unmatched: np.ndarray, sigma: float, cfg: dict,
                          guard: SurfaceGuard,
                          geometry: ExactPoseCache | None = None) -> np.ndarray:
    """Recheck true legality and visibility for a fixed point assignment."""
    if not _valid(q, cfg, guard, 'boundary_probe'):
        return unmatched.ravel().copy()
    if geometry is None:
        uv, _ = project(q, data['K'])
        mask = visible(q, data['K'], data['image'])
    else:
        uv, mask = geometry.get(q)
    result = unmatched.copy()
    ids = np.flatnonzero(slots >= 0)
    ids = ids[mask[slots[ids]]]
    if len(ids):
        z = (uv[slots[ids]] - data['xy'][ids]) / sigma
        radius = np.linalg.norm(z, axis=1)
        factor = np.ones_like(radius)
        large = radius > 1.
        factor[large] = np.sqrt(2. * radius[large] - 1.) / radius[large]
        result[ids] = z * factor[:, None] * np.sqrt(data['weight'][ids, None])
    return result.ravel()


def _checked_linearization(q: np.ndarray, data: dict, slots: np.ndarray,
                           delta: np.ndarray, unmatched: np.ndarray,
                           sigma: float, cfg: dict, guard: SurfaceGuard,
                           batch_settings: dict, counts: dict,
                           geometry: ExactPoseCache | None = None,
                           jacobian_fn: Callable = frozen_residual_and_jacobian):
    residual, analytic = _frozen_one(q, data, slots, delta, unmatched, sigma,
                                     geometry, jacobian_fn)
    if not batch_settings['boundary_probe']:
        return residual, analytic
    eps = batch_settings['boundary_probe_epsilon']
    p = len(delta)
    direction = np.where(np.arange(p) % 2, -1., 1.)
    plus = q.copy(); plus[:p] += eps * delta * direction
    minus = q.copy(); minus[:p] -= eps * delta * direction
    rp = _true_frozen_residual(plus, data, slots, unmatched, sigma, cfg, guard, geometry)
    rm = _true_frozen_residual(minus, data, slots, unmatched, sigma, cfg, guard, geometry)
    counts['probe_calls'] += 2
    actual = (rp - rm) / (2. * eps)
    predicted = analytic @ direction
    if np.all(np.abs(actual - predicted) <=
              batch_settings['boundary_probe_absolute_tolerance'] +
              batch_settings['boundary_probe_relative_tolerance'] * np.abs(actual)):
        return residual, analytic
    counts['boundary_fallbacks'] += 1
    numeric = np.empty_like(analytic)
    for axis in range(p):
        plus = q.copy(); plus[axis] += eps * delta[axis]
        minus = q.copy(); minus[axis] -= eps * delta[axis]
        rp = _true_frozen_residual(plus, data, slots, unmatched, sigma, cfg, guard, geometry)
        rm = _true_frozen_residual(minus, data, slots, unmatched, sigma, cfg, guard, geometry)
        numeric[:, axis] = (rp - rm) / (2. * eps)
        counts['probe_calls'] += 2
    return residual, numeric


def optimize_phase_batch(states: np.ndarray, data: dict, cfg: dict,
                         phase: str, *, batch_settings: dict | None = None,
                         components: Components | None = None):
    """Adjust starts together while preserving per-start assignment and state.

    A normal-equation iteration is counted as one function evaluation budget.
    This differs from SciPy's trust-region path and must be quality-compared.
    """
    q = np.asarray(states, dtype=float).copy()
    batch_settings = DEFAULT_SETTINGS if batch_settings is None else batch_settings
    components = Components() if components is None else components
    if q.ndim != 2 or q.shape[1] != 8 or len(q) > 16:
        raise ValueError('Expected at most sixteen eight-parameter starts')
    p, outer_count, budget, sigma, unmatched, original_match = _phase_settings(data, cfg, phase)
    geometry = components.geometry_factory(data) if batch_settings.get('cache_geometry', False) else None
    match = (lambda state: geometry.assign(state, phase, cfg)) if geometry is not None else original_match
    b = len(q)
    n_residual = 2 * len(data['xy'])
    guard = components.surface_guard_factory()
    counts = dict(matrix_steps=0, accepted_steps=0, rejected_steps=0,
                  invalid_trials=0, geometry_evaluations=0, matching_evaluations=0,
                  outer_updates=0, matrix_failures=0,
                  probe_calls=0, boundary_fallbacks=0)
    for _ in range(outer_count):
        slots = np.full((b, len(data['xy'])), -1, dtype=int)
        score = np.full(b, np.inf)
        active = np.zeros(b, dtype=bool)
        delta = np.zeros((b, p))
        for i in range(b):
            if not _valid(q[i], cfg, guard, 'outer'):
                continue
            score[i], slots[i], support = match(q[i]); counts['matching_evaluations'] += 1
            active[i] = support > 0
            delta[i] = _step_scale(q[i], p)
        if not active.any():
            break
        counts['outer_updates'] += 1
        origin = q.copy()
        damping = np.full(b, batch_settings['initial_damping'], dtype=float)
        # Accepted states change residuals and Jacobians; rejected states reuse
        # their previous linearization with increased candidate-specific damping.
        residual = np.zeros((b, n_residual), dtype=float)
        jacobian = np.zeros((b, n_residual, p), dtype=float)
        needs_linearization = active.copy()
        for _iteration in range(budget):
            for i in np.flatnonzero(needs_linearization):
                residual[i], jacobian[i] = _checked_linearization(
                    q[i], data, slots[i], delta[i], unmatched, sigma,
                    cfg, guard, batch_settings, counts, geometry,
                    components.jacobian_fn)
                counts['geometry_evaluations'] += 1
            needs_linearization[:] = False
            result = damped_steps(residual, jacobian, damping, active,
                                  diagonal_floor=batch_settings['diagonal_floor'],
                                  bound=batch_settings['normalized_step_bound'])
            counts['matrix_steps'] += int(active.sum())
            counts['matrix_failures'] += int((active & ~result.solved).sum())
            accepted = np.zeros(b, dtype=bool)
            attempted = active.copy()
            for i in np.flatnonzero(active & result.solved):
                step = result.step[i]
                if np.linalg.norm(step) < batch_settings['stop_step_norm']:
                    active[i] = False
                    attempted[i] = False
                    continue
                trial = q[i].copy()
                trial[:p] += step * delta[i]
                if not _valid(trial, cfg, guard, 'trial'):
                    counts['invalid_trials'] += 1
                    continue
                trial_score, _, _ = match(trial)
                counts['matching_evaluations'] += 1
                if trial_score < score[i] - batch_settings['score_improvement']:
                    q[i] = trial
                    score[i] = trial_score
                    accepted[i] = True
                    needs_linearization[i] = True
                    counts['accepted_steps'] += 1
                else:
                    counts['rejected_steps'] += 1
            damping = adjusted_damping(damping, accepted, attempted,
                                       decrease=batch_settings['damping_decrease'],
                                       increase=batch_settings['damping_increase'])
            if not active.any():
                break
        # The original optimizer stops the second outer pass if nothing moved.
        if np.all(np.linalg.norm(q - origin, axis=1) < 1e-10):
            break
    counts['full_surface_checks'] = guard.requests
    counts['geometry_cache_hits'] = geometry.hits if geometry is not None else 0
    counts['geometry_cache_misses'] = geometry.misses if geometry is not None else 0
    return q, counts


def solve_starts_batch(observation: dict, starts: list, cfg: dict,
                       *, batch_settings: dict | None = None,
                       components: Components | None = None,
                       return_teacher_states: bool = False):
    """Return the original 16-candidate contract with parents retained."""
    beginning = time.perf_counter()
    components = Components() if components is None else components
    data, state = input_points(observation)
    if state in ('NO_ROI', 'UNSUPPORTED_ROI_COUNT', 'INVALID_ROI', 'NO_OBSERVATIONS'):
        result = dict(candidates=[], candidate_limit=16, empty_slots=16, status=state,
                      work_counts=dict(refined_starts=0, matrix_steps=0),
                      timings=dict(total_ms=(time.perf_counter() - beginning) * 1000))
        if return_teacher_states:
            result['teacher_states'] = []
        return result
    original = np.asarray(starts[:16], dtype=float).reshape(-1, 8)
    guard = components.surface_guard_factory()
    valid_ids = [i for i, q in enumerate(original)
                 if _valid(q, cfg, guard, 'parent')]
    refined = original.copy()
    coarse_counts = strict_counts = {}
    if valid_ids:
        block = original[valid_ids]
        if cfg.get('coarse', {}).get('enabled', False):
            optimizer = components.optimizer_fn or optimize_phase_batch
            block, coarse_counts = optimizer(block, data, cfg, 'coarse',
                                             batch_settings=batch_settings,
                                             components=components)
        optimizer = components.optimizer_fn or optimize_phase_batch
        block, strict_counts = optimizer(block, data, cfg, 'strict',
                                         batch_settings=batch_settings,
                                         components=components)
        refined[valid_ids] = block
    pool = []
    reports = []
    for i, q in enumerate(original):
        if i not in valid_ids:
            reports.append(dict(reason='INVALID_PARENT'))
            continue
        parent_score, _, parent_support = assign(q, data)
        if parent_support:
            pool.append((parent_score, q, i, 'parent'))
        final_q = refined[i]
        final_score, _, final_support = assign(final_q, data)
        reports.append(dict(reason='COMPLETE' if final_support else 'ALL_UNMATCHED',
                            initial=parent_score, score=final_score,
                            initial_support=parent_support, support=final_support))
        if final_support:
            pool.append((final_score, final_q, i, 'refined'))
    output, seen = [], set()
    for score, q, parent, kind in sorted(pool, key=lambda item: (item[0], item[2], item[3])):
        identity = tuple(np.round(q, 10))
        if identity in seen:
            continue
        entry = candidate(q, len(output) + 1, source='v056_' + kind,
                          parent_index=parent, observation_cost=score)
        if _valid(q, cfg, guard, 'final'):
            seen.add(identity)
            output.append(entry)
        if len(output) == 16:
            break
    result = dict(candidates=output, candidate_limit=16,
                empty_slots=16 - len(output),
                status=state if output else 'NO_SUPPORTED_CANDIDATE',
                work_counts=dict(refined_starts=len(valid_ids),
                                 actual_start_slots=len(original),
                                 matrix_steps=coarse_counts.get('matrix_steps', 0) +
                                              strict_counts.get('matrix_steps', 0),
                                 geometry_evaluations=coarse_counts.get('geometry_evaluations', 0) +
                                                      strict_counts.get('geometry_evaluations', 0)),
                start_reports=reports, stage_counts=dict(coarse=coarse_counts,
                                                         strict=strict_counts),
                timings=dict(total_ms=(time.perf_counter() - beginning) * 1000))
    if return_teacher_states:
        # Offline training only: one entry per input start, including states
        # discarded by final ranking. Do not infer these from the Top-16 pool.
        result['teacher_states'] = [
            dict(parent_index=i, valid_parent=i in valid_ids,
                 start=original[i].tolist(), refined=refined[i].tolist(),
                 report=reports[i]) for i in range(len(original))]
    return result
