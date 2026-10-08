"""Accept only complete, nonregressing S0 known-data results."""
import hashlib
import json
from pathlib import Path
from .common import ROOT, HISTORY, RUN, load, dump, status

def main():
    checks = {}
    for scope, total, target, top1 in [('development',500,385,316),('known512',512,396,335)]:
        path = RUN/'s0'/('regression_'+scope+'_v1')
        s = json.loads((path/'summary.json').read_text())
        assert s['passed'] and s['completed']==total and s['hits']>=target and s['top1']>=top1
        assert not s['losses'] and not s['failed_stages']
        checks[scope] = s
    frozen = json.loads((HISTORY/'p5/frozen_balanced_solver.json').read_text())
    for source, digest in frozen['source_versions'].items():
        assert hashlib.sha256(Path(source).read_bytes()).hexdigest()==digest, source
    manifest = {str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in
        (ROOT/'tools/pose_speedup_v01').glob('*.py') if p.name in
        ('surface_guard.py','stable_reference.py','result_journal.py','common.py')}
    value = dict(version='R_stable_v01', known_data_regressions=checks,
        source_versions=manifest, historical_sources_unchanged=True,
        independent_confirmation=False, baseline_reuse_for_accuracy_only=True,
        legacy_config=frozen['legacy_config'], default_replaced=False)
    dump(RUN/'s0/stable_reference.json',value)
    status('S0','STABLE_REFERENCE_ESTABLISHED',summaries=checks,next='S1 actual single-process timing')
if __name__ == '__main__': main()
