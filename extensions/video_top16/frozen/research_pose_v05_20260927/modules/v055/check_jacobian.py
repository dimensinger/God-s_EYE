"""Small deterministic checks; does not run the fixed 100/500 frame sets."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from modules.v055.jacobian import (frozen_residual_and_jacobian,
                                   project_with_jacobian)
from modules.v055.optimizer import _checked_jacobian
from tools.pose_speedup_v041.geometry import project
from tools.pose_speedup_v041.residuals import vector_huber


OUT = Path(__file__).with_name("jacobian_checks.json")
K = np.array([[1920., 0., 640.], [0., 1920., 360.], [0., 0., 1.]])
RNG = np.random.default_rng(20260927)


def central_difference(function, q, step=1e-6):
    base = np.asarray(function(q))
    jac = np.empty(base.shape + q.shape)
    for j in range(len(q)):
        right = q.copy(); right[j] += step
        left = q.copy(); left[j] -= step
        jac[..., j] = (np.asarray(function(right)) - np.asarray(function(left))) / (2. * step)
    return jac


def assert_close(analytic, numeric, name):
    error = np.abs(analytic - numeric)
    threshold = 1e-5 + 1e-4 * np.abs(numeric)
    passed = bool(np.all(error <= threshold))
    return dict(name=name, passed=passed,
                max_absolute_error=float(error.max(initial=0)),
                max_error_over_allowed=float(np.max(error / threshold, initial=0)))


def one_state(q, label):
    xy, deriv = project_with_jacobian(q, K)
    old_xy, _ = project(q, K)
    rows = [dict(name=f"{label}: projection values",
                 passed=bool(np.allclose(xy, old_xy, rtol=0, atol=1e-9)),
                 max_absolute_error=float(np.max(np.abs(xy-old_xy))))]
    rows.append(assert_close(deriv, central_difference(lambda x: project(x, K)[0], q),
                             f"{label}: projection derivative"))

    slots = np.array([0, 3, -1, 5, 9, 12], dtype=int)
    observed = xy[np.array([0, 3, 0, 5, 9, 12])].copy()
    observed += np.array([[0., 0.], [1., -2.], [0., 0.], [8., -7.], [-4., 3.], [2., 9.]])
    weights = np.array([.9, .2, .8, 1., .7, .4])
    mask = np.ones(14, dtype=bool); mask[12] = False
    for stage, width, scale_px in (("strict", 8, 3.), ("coarse", 6, 24.)):
        delta = np.r_[[np.radians(20.)] * 3, [3.] * 3, [np.radians(20.)] * 2][:width]
        unmatched = np.zeros_like(observed)
        unmatched[:, 0] = np.sqrt(2. * (20. / 3. - .5) * weights)

        def old_residual(state):
            now_xy, _ = project(state, K)
            out = unmatched.copy()
            ids = np.flatnonzero(slots >= 0)
            ids = ids[mask[slots[ids]]]
            if len(ids):
                # The original strict residual uses vector_huber(..., 3 px).
                # The coarse stage has the same radial Huber with a ROI scale.
                if stage == "strict":
                    out[ids] = vector_huber(now_xy[slots[ids]]-observed[ids], weights[ids])
                else:
                    z = (now_xy[slots[ids]]-observed[ids]) / scale_px
                    radius = np.linalg.norm(z, axis=1)
                    factor = np.ones_like(radius)
                    large = radius > 1.
                    factor[large] = np.sqrt(2*radius[large]-1) / radius[large]
                    out[ids] = z * factor[:, None] * np.sqrt(weights[ids, None])
            return out.ravel()

        residual, jac = frozen_residual_and_jacobian(q, K, observed, weights, slots,
                                                     delta, unmatched, scale_px, mask)
        rows.append(dict(name=f"{label}: {stage} residual values",
                         passed=bool(np.allclose(residual, old_residual(q), rtol=0, atol=1e-9)),
                         max_absolute_error=float(np.max(np.abs(residual-old_residual(q))))))
        numeric = central_difference(lambda step: old_residual(q + np.pad(step*delta, (0,8-width))),
                                     np.zeros(width))
        rows.append(assert_close(jac, numeric, f"{label}: {stage} residual derivative"))
    return rows


def main():
    states = [(np.array([0., 0., 0., 0., 0., 30., 0., 0.]), "zero rotation and zero layers"),
              (np.array([1e-9, -2e-9, 3e-9, 1., -1., 16., .2, -.3]), "tiny rotation near camera"),
              (np.array([1.2, -.7, .6, 2., -1., 45., -.6, .8]), "large rotation far camera")]
    for n in range(12):
        q = np.r_[RNG.normal(size=3)*RNG.uniform(.1, 2.), RNG.normal(size=2)*2.,
                  RNG.uniform(15., 60.), RNG.uniform(-.7, .7, size=2)]
        states.append((q, f"random {n:02d}"))
    rows = [row for q,label in states for row in one_state(q,label)]
    counter = dict(probe_calls=0, boundary_fallbacks=0)
    discontinuous = lambda step: np.array([float(step[0] > 0.)])
    fallback = _checked_jacobian(np.zeros(6), np.zeros((1,6)),
                                 discontinuous, counter)
    rows.append(dict(name="discontinuous residual activates numerical fallback",
                     passed=bool(counter['boundary_fallbacks']==1 and
                                 counter['probe_calls']==2 and
                                 fallback[0,0] > 1e5),
                     fallback_calls=counter['boundary_fallbacks']))
    result = dict(states=len(states), comparisons=len(rows), passed=sum(r["passed"] for r in rows),
                  failed=[r for r in rows if not r["passed"]],
                  worst_ratio=max(r.get("max_error_over_allowed", 0.) for r in rows), rows=rows)
    OUT.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps({k: result[k] for k in ("states", "comparisons", "passed", "failed", "worst_ratio")}, indent=2))
    if result["failed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
