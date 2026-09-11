"""Re-solve 272 frozen systems and compare with frozen homotopy roots."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / 'test/positionSolve'))
import numpy as np
from benchmark_cube_2x2_fixed_templates import set_error, complete_roots
from cube_pnp_polynomial import QuadraticPolynomialSystem
from cube_2x2_projective_template import ProjectiveTemplateBank, solve_projective_template_full

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--python', action='store_true')
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    ref = ROOT / 'test/positionSolve/reference'
    report = json.loads((ref / 'projective_template_validation_20260911.json').read_text())
    for kind in ('roots', 'systems'):
        path = ref / report[f'oracle_{kind}']
        if hashlib.sha256(path.read_bytes()).hexdigest() != report[f'oracle_{kind}_sha256']:
            raise RuntimeError(f'Frozen oracle hash mismatch: {path}')
    bank = ProjectiveTemplateBank()
    records = []
    with np.load(ref / report['oracle_roots'], allow_pickle=False) as roots, np.load(
            ref / report['oracle_systems'], allow_pickle=False) as data:
        for i in range(272):
            system = QuadraticPolynomialSystem(
                data[f'quadratic_{i}'], data[f'linear_{i}'], data[f'constant_{i}'],
                ('lambda0', 'lambda1', 'lambda2', 'lambda3', 'c', 's'))
            result, detail = solve_projective_template_full(system, bank=bank, native=not args.python)
            omitted = int(data[f'omitted_{i}'])
            if omitted != detail.omitted_equation:
                raise RuntimeError(f'Case {i}: changed square subsystem; retrack oracle or force identical omitted equation')
            expected = roots[f'oracle_{i}']
            square_error = set_error(result.roots, expected)
            complete_error = set_error(complete_roots(system, result.roots), complete_roots(system, expected))
            keep = [j for j in range(7) if j != omitted]
            residual = max(float(np.max(np.abs(system.evaluate(r)[keep]))) for r in expected)
            passed = (result.roots.shape == (32, 6) and square_error < 1e-7
                      and complete_error < 1e-7 and residual < 1e-7 and not detail.dynamic_fallback)
            records.append(dict(case=i, passed=bool(passed), square_set_error=square_error,
                                complete_set_error=complete_error, oracle_residual=residual))
            if not passed:
                raise RuntimeError(f'Oracle mismatch: {records[-1]}')
    output = dict(summary=dict(cases=len(records), passed=sum(r['passed'] for r in records),
                  square_set_error_max=max(r['square_set_error'] for r in records),
                  complete_set_error_max=max(r['complete_set_error'] for r in records),
                  mode='frozen homotopy root replay, no Julia path retracking'), records=records)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(output, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(output['summary'], indent=2))

if __name__ == '__main__':
    main()
