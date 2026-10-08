"""Small, geometry-free checks for the batched linear algebra kernel."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from modules.v056.batch_lm import adjusted_damping, damped_steps


def main() -> None:
    rng = np.random.default_rng(20260927)
    outcome = {}
    for parameters in (6, 8):
        candidates, rows = 16, 18
        jac = rng.normal(size=(candidates, rows, parameters))
        residual = rng.normal(size=(candidates, rows))
        damping = np.geomspace(1e-4, 1e2, candidates)
        active = np.ones(candidates, bool)
        active[-1] = False
        result = damped_steps(residual, jac, damping, active)
        errors = []
        for i in range(candidates - 1):
            h = jac[i].T @ jac[i]
            d = np.maximum(np.diag(h), 1e-8)
            expected = np.linalg.solve(h + damping[i] * np.diag(d), -jac[i].T @ residual[i])
            errors.append(float(np.max(np.abs(np.clip(expected, -1, 1) - result.step[i]))))
        assert bool(result.solved[:-1].all()) and not result.solved[-1]
        assert np.array_equal(result.step[-1], np.zeros(parameters))
        assert max(errors) < 1e-11
        outcome[f"{parameters}_parameters"] = {"checked_candidates": candidates - 1,
                                               "maximum_step_error": max(errors)}

    old = np.array([1., 1., 1., 1.])
    changed = adjusted_damping(old, np.array([True, False, False, False]),
                               np.array([True, True, False, False]))
    assert np.allclose(changed, [1/3, 10, 1, 1])
    outcome["independent_damping"] = changed.tolist()
    target = Path(__file__).with_name("batch_lm_checks.json")
    target.write_text(json.dumps(outcome, indent=2), encoding="utf-8")
    print(json.dumps(outcome, indent=2))


if __name__ == "__main__":
    main()
