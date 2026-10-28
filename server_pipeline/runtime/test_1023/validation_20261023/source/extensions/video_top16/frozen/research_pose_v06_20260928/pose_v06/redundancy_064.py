"""v0.6.4 isolated experiments: omit online probes and bound rejected trials.

This module does not edit v0.5.  A uses the original optimizer with
``boundary_probe=False``.  B copies only the optimizer's control loop so that
it can inspect the acceptance threshold immediately before a trial match.
Its projection, self-visibility, legality, assignment, and final ranking are
the original functions (or a previously accepted exact replacement).
"""
from __future__ import annotations

from contextlib import ExitStack
from dataclasses import dataclass
from unittest.mock import patch

import numpy as np

from modules.v056 import batch_pose as bp
from tools.pose_speedup_v041.coarse import rho as coarse_rho, scale
from tools.pose_speedup_v041.refine import rho as strict_rho


@dataclass
class BoundCounts:
    skips: int = 0
    computed: int = 0
    ambiguous: int = 0


def assignment_lower_bound(q: np.ndarray, data: dict, phase: str,
                           cfg: dict, geometry) -> float:
    """Relax the one-to-one constraint, preserving all original row costs.

    The minimum for each observation includes its own unmatched option.
    Every feasible one-to-one assignment must pay at least this sum.  The
    caller must already have checked the same pose's legality and must use
    exact visibility for *this* pose.  This result is a lower bound on the
    original score; it is never an accepted score.
    """
    uv, mask = geometry.get(q)
    n = len(data['xy'])
    if not n:
        return float('nan')
    distance = np.linalg.norm(data['xy'][:, None] - uv[None], axis=-1)
    kind_ok = data['kind'][:, None] == (np.arange(14) >= 8)[None, :]
    if phase == 'strict':
        good = kind_ok & mask[None, :] & (distance <= 40.)
        cost = strict_rho(distance) * data['weight'][:, None]
        penalty = strict_rho(20.) * data['weight']
    elif phase == 'coarse':
        settings = cfg['coarse']
        d = distance / scale(data)
        good = kind_ok & mask[None, :] & (d <= settings['radius_roi'])
        cost = coarse_rho(d, settings['sigma_roi']) * data['weight'][:, None]
        penalty = coarse_rho(settings['unmatched_roi'], settings['sigma_roi']) * data['weight']
    else:
        raise ValueError(phase)
    if not np.isfinite(cost).all() or not np.isfinite(penalty).all():
        return float('nan')
    relaxed = np.minimum(np.min(np.where(good, cost, np.inf), axis=1), penalty)
    return float(np.sum(relaxed) / n)


def safe_to_reject(lower: float, threshold: float, *, relative_margin: float = 1e-12) -> bool:
    """Numerically conservative rejection; uncertainty only causes extra work."""
    if not np.isfinite(lower) or not np.isfinite(threshold):
        return False
    margin = relative_margin * max(1.0, abs(lower), abs(threshold))
    return bool(lower > threshold + margin)


def optimize_phase_with_bound(states: np.ndarray, data: dict, cfg: dict,
                              phase: str, *, batch_settings: dict | None = None):
    """The v0.5.6 loop with a single conservative early reject at trial match."""
    q = np.asarray(states, dtype=float).copy()
    batch_settings = bp.DEFAULT_SETTINGS if batch_settings is None else batch_settings
    if q.ndim != 2 or q.shape[1] != 8 or len(q) > 16:
        raise ValueError('Expected at most sixteen eight-parameter starts')
    p, outer_count, budget, sigma, unmatched, original_match = bp._phase_settings(data, cfg, phase)
    geometry = bp.ExactPoseCache(data) if batch_settings.get('cache_geometry', False) else None
    # The bound needs the exact pose cache regardless of the legacy cache
    # setting.  For no-cache configurations, keep the old assignment path and
    # let the cache serve only the bound; the matcher remains authoritative.
    bound_geometry = geometry if geometry is not None else bp.ExactPoseCache(data)
    match = (lambda state: geometry.assign(state, phase, cfg)) if geometry is not None else original_match
    b = len(q)
    n_residual = 2 * len(data['xy'])
    guard = bp.SurfaceGuard()
    counts = dict(matrix_steps=0, accepted_steps=0, rejected_steps=0,
                  invalid_trials=0, geometry_evaluations=0, matching_evaluations=0,
                  outer_updates=0, matrix_failures=0, probe_calls=0,
                  boundary_fallbacks=0, bound_checks=0, bound_skips=0,
                  bound_ambiguous=0, bound_audit_checked=0,
                  bound_audit_violations=0)
    for _ in range(outer_count):
        slots = np.full((b, len(data['xy'])), -1, dtype=int)
        score = np.full(b, np.inf)
        active = np.zeros(b, dtype=bool)
        delta = np.zeros((b, p))
        for i in range(b):
            if not bp._valid(q[i], cfg, guard, 'outer'):
                continue
            score[i], slots[i], support = match(q[i]); counts['matching_evaluations'] += 1
            active[i] = support > 0
            delta[i] = bp._step_scale(q[i], p)
        if not active.any():
            break
        counts['outer_updates'] += 1
        origin = q.copy()
        damping = np.full(b, batch_settings['initial_damping'], dtype=float)
        residual = np.zeros((b, n_residual), dtype=float)
        jacobian = np.zeros((b, n_residual, p), dtype=float)
        needs_linearization = active.copy()
        for _iteration in range(budget):
            for i in np.flatnonzero(needs_linearization):
                residual[i], jacobian[i] = bp._checked_linearization(
                    q[i], data, slots[i], delta[i], unmatched, sigma,
                    cfg, guard, batch_settings, counts, geometry)
                counts['geometry_evaluations'] += 1
            needs_linearization[:] = False
            result = bp.damped_steps(residual, jacobian, damping, active,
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
                if not bp._valid(trial, cfg, guard, 'trial'):
                    counts['invalid_trials'] += 1
                    continue
                lower = assignment_lower_bound(trial, data, phase, cfg, bound_geometry)
                counts['bound_checks'] += 1
                threshold = score[i] - batch_settings['score_improvement']
                if safe_to_reject(lower, threshold):
                    if batch_settings.get('audit_bound', False):
                        audited_score, _, _ = match(trial)
                        counts['matching_evaluations'] += 1
                        counts['bound_audit_checked'] += 1
                        if (audited_score < threshold or
                                lower > audited_score + 1e-12):
                            counts['bound_audit_violations'] += 1
                            raise AssertionError(
                                f'Unsafe bound: lower={lower}, exact={audited_score}, threshold={threshold}')
                    counts['bound_skips'] += 1
                    counts['rejected_steps'] += 1
                    continue
                if not np.isfinite(lower) or not np.isfinite(threshold):
                    counts['bound_ambiguous'] += 1
                trial_score, _, _ = match(trial)
                counts['matching_evaluations'] += 1
                if batch_settings.get('audit_bound', False):
                    counts['bound_audit_checked'] += 1
                    if np.isfinite(lower) and lower > trial_score + 1e-12:
                        counts['bound_audit_violations'] += 1
                        raise AssertionError(
                            f'Bound exceeds exact match: lower={lower}, exact={trial_score}')
                if trial_score < threshold:
                    q[i] = trial
                    score[i] = trial_score
                    accepted[i] = True
                    needs_linearization[i] = True
                    counts['accepted_steps'] += 1
                else:
                    counts['rejected_steps'] += 1
            damping = bp.adjusted_damping(damping, accepted, attempted,
                                       decrease=batch_settings['damping_decrease'],
                                       increase=batch_settings['damping_increase'])
            if not active.any():
                break
        if np.all(np.linalg.norm(q - origin, axis=1) < 1e-10):
            break
    counts['full_surface_checks'] = guard.requests
    counts['geometry_cache_hits'] = geometry.hits if geometry is not None else 0
    counts['geometry_cache_misses'] = geometry.misses if geometry is not None else 0
    counts['bound_geometry_cache_misses'] = bound_geometry.misses
    return q, counts


def adjust(observation: dict, starts: list, cfg: dict, *, batch_settings: dict,
           variant: str = 'A', compiled_geometry: bool = False,
           compiled_jacobian: bool = False, audit_bound: bool = False):
    """Run A or B over the same R1 starts; all patches end with this call."""
    if variant not in ('A', 'B', 'B0'):
        raise ValueError(variant)
    settings = dict(batch_settings)
    settings['boundary_probe'] = variant == 'B0' and batch_settings['boundary_probe']
    settings['audit_bound'] = audit_bound
    with ExitStack() as stack:
        if variant in ('B', 'B0'):
            stack.enter_context(patch.object(bp, 'optimize_phase_batch', optimize_phase_with_bound))
        if compiled_geometry:
            from pose_v06.native_solver import _compiled_geometry
            stack.enter_context(_compiled_geometry(compile_jacobian=compiled_jacobian))
        return bp.solve_starts_batch(observation, starts, cfg,
                                     batch_settings=settings)
