"""v0.5.5 isolated replay of the legacy solver with analytic Jacobians.

Only the Jacobian callbacks differ from the original coarse/refine routines.
No changes to the shared v0.4.1 files or global monkeypatching are needed.
"""
from __future__ import annotations

import time

import numpy as np
from scipy.optimize import least_squares

from modules.v055.jacobian import frozen_residual_and_jacobian
from tools.pose_speedup_v01.surface_guard import SurfaceGuard
from tools.pose_speedup_v041.coarse import scale, rho as coarse_rho, wide_assign
from tools.pose_speedup_v041.geometry import project, visible
from tools.pose_speedup_v041.refine import (assign, candidate, in_distance_domain,
                                           input_points, matched_error_px)
from tools.pose_speedup_v041.residuals import vector_huber, vector_unmatched


def _jacobian(state, data, slots, delta, unmatched, scale_px):
    mask = visible(state, data['K'], data['image'])
    _, jac = frozen_residual_and_jacobian(state, data['K'], data['xy'],
                                          data['weight'], slots, delta,
                                          unmatched, scale_px, mask)
    return jac


def _checked_jacobian(step, analytic, residual, counters):
    """Detect a local discontinuity and use the original residual for that step.

    One symmetric directional probe catches visibility, domain, and guard
    changes without pretending those discrete changes have smooth derivatives.
    This check is diagnostic as well as a conservative fallback; it cannot
    prove that *every* direction is smooth.
    """
    eps = 1e-6
    direction = np.where(np.arange(len(step)) % 2, -1., 1.)
    numeric = (residual(step + eps*direction) - residual(step - eps*direction))/(2*eps)
    predicted = analytic @ direction
    counters['probe_calls'] += 2
    if np.all(np.abs(numeric-predicted) <= 1e-3 + 1e-3*np.abs(numeric)):
        return analytic
    counters['boundary_fallbacks'] += 1
    result = np.empty_like(analytic)
    for j in range(len(step)):
        offset=np.zeros_like(step);offset[j]=eps
        result[:,j]=(residual(step+offset)-residual(step-offset))/(2*eps)
    return result


def coarse_prepare_analytic(q, data, cfg):
    settings = cfg['coarse']; q = np.array(q, float, copy=True)
    guard = SurfaceGuard(); calls = steps = jac_calls = 0
    checks=dict(probe_calls=0,boundary_fallbacks=0)
    initial, slots, initial_support = wide_assign(q, data, settings)
    for _ in range(settings['outer']):
        score, slots, support = wide_assign(q, data, settings)
        if not support: break
        origin = q.copy()
        delta = np.r_[[np.radians(20.)]*3,
                      [max(np.linalg.norm(q[3:6]), 3.)*.15]*3]
        unmatched = np.zeros((len(data['xy']), 2))
        unmatched[:, 0] = np.sqrt(2 * coarse_rho(settings['unmatched_roi'],
                                                  settings['sigma_roi']) * data['weight'])
        sigma = scale(data) * settings['sigma_roi']

        def state_at(step):
            state = origin.copy(); state[:6] += step*delta
            return state

        def residual(step):
            nonlocal calls
            calls += 1; state = state_at(step)
            if not in_distance_domain(state, cfg) or not guard.valid(candidate(state),'coarse'):
                return unmatched.ravel()
            uv, _ = project(state, data['K'])
            mask = visible(state, data['K'], data['image'])
            out = unmatched.copy()
            ids = np.flatnonzero(slots >= 0); ids = ids[mask[slots[ids]]]
            z = (uv[slots[ids]]-data['xy'][ids])/sigma
            r = np.linalg.norm(z, axis=1); factor = np.ones_like(r); large = r>1
            factor[large] = np.sqrt(2*r[large]-1)/r[large]
            out[ids] = z*factor[:,None]*np.sqrt(data['weight'][ids,None])
            return out.ravel()

        def jacobian(step):
            nonlocal jac_calls
            jac_calls += 1; state = state_at(step)
            if not in_distance_domain(state, cfg) or not guard.valid(candidate(state),'coarse_jac'):
                return np.zeros((2*len(data['xy']),6))
            analytic=_jacobian(state, data, slots, delta, unmatched, sigma)
            return _checked_jacobian(step,analytic,residual,checks)

        fit = least_squares(residual, np.zeros(6), jac=jacobian,
                            bounds=(-np.ones(6), np.ones(6)),
                            max_nfev=settings['max_nfev'], ftol=1e-5, xtol=1e-5, gtol=1e-5)
        steps += fit.nfev; trial = state_at(fit.x)
        if in_distance_domain(trial,cfg) and guard.valid(candidate(trial),'coarse_accept'):
            new, _, _ = wide_assign(trial,data,settings)
            if new < score - 1e-10: q = trial
        if np.linalg.norm(q-origin)<1e-10: break
    final, _, support = wide_assign(q,data,settings)
    return q, dict(initial_cost=initial,final_cost=final,
                   initial_support=initial_support,final_support=support,
                   residual_calls=calls, optimizer_steps=steps,
                   jacobian_calls=jac_calls,scale_px=scale(data),**checks)


def refine_one_analytic(q, data, cfg):
    q = np.asarray(q,float).copy(); guard=SurfaceGuard()
    calls=counted_steps=updates=domain_rejections=jac_calls=0
    checks=dict(probe_calls=0,boundary_fallbacks=0)
    if not in_distance_domain(q,cfg) or not guard.valid(candidate(q),'initial'):
        return None,dict(reason='INVALID_DOMAIN_OR_FULL_SURFACE_DEPTH',residual_calls=0,
                         optimizer_steps=0,jacobian_calls=0)
    score,slots,support=assign(q,data); initial=score; initial_support=support
    initial_error=matched_error_px(q,data,slots); coarse_report=None
    if cfg.get('coarse',{}).get('enabled',False):
        q,coarse_report=coarse_prepare_analytic(q,data,cfg)
        calls+=coarse_report['residual_calls'];counted_steps+=coarse_report['optimizer_steps']
        jac_calls+=coarse_report['jacobian_calls']
        score,slots,support=assign(q,data)
        coarse_report['strict_support_after_coarse']=support
    if not support:
        return q,dict(reason='ALL_UNMATCHED',residual_calls=calls,
                      optimizer_steps=counted_steps,jacobian_calls=jac_calls,
                      score=score,initial=initial,support=0,
                      initial_support=initial_support,coarse=coarse_report)
    for _ in range(cfg['refinement']['outer']):
        score,slots,support=assign(q,data)
        if not support: break
        origin=q.copy()
        delta=np.array([np.radians(20)]*3+[max(np.linalg.norm(q[3:6]),3.)*.15]*3+
                       [np.radians(20)]*2)
        unmatched=vector_unmatched(data['weight'])

        def state_at(step):
            return origin+step*delta

        def residual(step):
            nonlocal calls,domain_rejections
            calls+=1;state=state_at(step)
            if not in_distance_domain(state,cfg):
                domain_rejections+=1;return unmatched.ravel()
            if not guard.valid(candidate(state),'residual'):return unmatched.ravel()
            uv,_=project(state,data['K']); mask=visible(state,data['K'],data['image'])
            out=vector_unmatched(data['weight'])
            ids=np.flatnonzero(slots>=0);ids=ids[mask[slots[ids]]]
            out[ids]=vector_huber(uv[slots[ids]]-data['xy'][ids],data['weight'][ids])
            return out.ravel()

        def jacobian(step):
            nonlocal jac_calls
            jac_calls+=1;state=state_at(step)
            if not in_distance_domain(state,cfg) or not guard.valid(candidate(state),'residual_jac'):
                return np.zeros((2*len(data['xy']),8))
            analytic=_jacobian(state,data,slots,delta,unmatched,3.)
            return _checked_jacobian(step,analytic,residual,checks)

        fit=least_squares(residual,np.zeros(8),jac=jacobian,
                          bounds=(-np.ones(8),np.ones(8)),max_nfev=cfg['refinement']['max_nfev'],
                          ftol=1e-5,xtol=1e-5,gtol=1e-5)
        counted_steps+=fit.nfev;trial=state_at(fit.x);updates+=1
        if not in_distance_domain(trial,cfg):domain_rejections+=1
        elif guard.valid(candidate(trial),'acceptance'):
            new,_,_=assign(trial,data)
            if new<score-1e-10:q=trial;score=new
        if np.linalg.norm(q-origin)<1e-10:break
    final,final_slots,support=assign(q,data)
    return q,dict(reason='COMPLETE',initial=initial,score=final,support=support,
                  initial_support=initial_support,initial_mean_error_px=initial_error,
                  final_mean_error_px=matched_error_px(q,data,final_slots),
                  residual_calls=calls,optimizer_steps=counted_steps,jacobian_calls=jac_calls,
                  correspondence_updates=updates,full_surface_checks=guard.requests,
                  distance_domain_rejections=domain_rejections,coarse=coarse_report,
                  probe_calls=checks['probe_calls']+(coarse_report or {}).get('probe_calls',0),
                  boundary_fallbacks=checks['boundary_fallbacks']+
                  (coarse_report or {}).get('boundary_fallbacks',0))


def solve_starts_analytic(observation, starts, cfg):
    beginning=time.perf_counter();data,state=input_points(observation)
    if state in ('NO_ROI','UNSUPPORTED_ROI_COUNT','INVALID_ROI','NO_OBSERVATIONS'):
        return dict(candidates=[],candidate_limit=16,empty_slots=16,status=state,
                    work_counts=dict(refined_starts=0,residual_calls=0,jacobian_calls=0),
                    timings=dict(total_ms=(time.perf_counter()-beginning)*1000))
    guard=SurfaceGuard();pool=[];reports=[];seen=set()
    for rank,q in enumerate(starts[:16]):
        q=np.asarray(q,float)
        if not in_distance_domain(q,cfg) or not guard.valid(candidate(q),'parent'):
            reports.append(dict(reason='INVALID_PARENT'));continue
        score,_,support=assign(q,data)
        if support:pool.append((score,q,rank,'parent'))
        result,report=refine_one_analytic(q,data,cfg);reports.append(report)
        if result is not None and report.get('support',0)>0:
            pool.append((report['score'],result,rank,'refined'))
    output=[]
    for score,q,parent,kind in sorted(pool,key=lambda x:(x[0],x[2],x[3])):
        identity=tuple(np.round(q,10))
        if identity in seen:continue
        c=candidate(q,len(output)+1,source='v055_'+kind,
                    parent_index=parent,observation_cost=score)
        if in_distance_domain(q,cfg) and guard.valid(c,'final'):
            seen.add(identity);output.append(c)
        if len(output)==16:break
    return dict(candidates=output,candidate_limit=16,empty_slots=16-len(output),
                status=state if output else 'NO_SUPPORTED_CANDIDATE',
                work_counts=dict(refined_starts=sum(r.get('reason')!='INVALID_PARENT' for r in reports),
                                 residual_calls=sum(r.get('residual_calls',0) for r in reports),
                                 jacobian_calls=sum(r.get('jacobian_calls',0) for r in reports),
                                 distance_domain_rejections=sum(r.get('distance_domain_rejections',0) for r in reports),
                                 optimizer_steps=sum(r.get('optimizer_steps',0) for r in reports),
                                 actual_start_slots=len(starts[:16])),
                start_reports=reports,timings=dict(total_ms=(time.perf_counter()-beginning)*1000))
