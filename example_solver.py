"""Run a synthetic fixed-correspondence example from any working directory."""
import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / 'test/positionSolve'))
from benchmark_cube_2x2_fixed_templates import cases, system_and_target, complete_roots
from cube_2x2_projective_template import ProjectiveTemplateBank, solve_projective_template_full

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--python', action='store_true', help='Use portable Python polish')
    args = parser.parse_args()
    system, _, _ = system_and_target(cases()[0])
    result, diagnostics = solve_projective_template_full(
        system, bank=ProjectiveTemplateBank(), native=not args.python)
    assert result.roots.shape == (32, 6)
    print('Square-system roots:', result.roots.shape)
    print('Seven-equation roots:', len(complete_roots(system, result.roots)))
    print('Diagnostics:', diagnostics)
