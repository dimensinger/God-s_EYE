"""Freeze C9 only after complete C7 quality, population speed and output checks."""
import hashlib, json
from datetime import datetime, timezone
from pathlib import Path
from tools.pose_speedup_v01.common import ROOT, dump
from .run_visibility_prepared import OUT, NAME, source_versions


def main():
    stable, sources = source_versions()
    timing = json.loads((OUT/'timing500/summary.json').read_text())
    audit = json.loads((OUT/'timing500/output_audit.json').read_text())
    if not (timing['full500_latency_measured'] and timing['measurements']==1000
            and timing['outputs_identical'] and timing['sources_unchanged'] and audit['passed']):
        raise RuntimeError('Complete clean population evidence is required before freezing')
    if timing['p95_reduction_percent'] < 5:
        raise RuntimeError('C7 has not met the prespecified population p95 improvement')
    if timing['latency_ms'][NAME]['p50'] > timing['latency_ms']['R_work']['p50']:
        raise RuntimeError('Median latency worsened; do not automatically freeze')
    diagnostic = json.loads((OUT/'timing12/summary.json').read_text())
    if not all(new <= .95*old for new,old in zip(diagnostic['per_round_p95_ms'][NAME],
                                               diagnostic['per_round_p95_ms']['R_work'])):
        raise RuntimeError('Repeated diagnostic p95 improvement was not consistent')
    quality = {}
    for scope,count in (('development',500),('known512',512)):
        result = json.loads((OUT/scope/'summary.json').read_text())
        tolerance = json.loads((OUT/scope/'coverage_assessment.json').read_text())
        if not (result['passed'] and result['completed']==count and not result['errors']
                and tolerance['comparable_subset_pass']):
            raise RuntimeError('Known-data quality evidence is incomplete: '+scope)
        quality[scope] = dict(top16=result['hits'],top1=result['top1'],frames=count,
            nonidentical=result['nonidentical_frames'],coverage_summary=tolerance['summary'])
    native = json.loads((OUT/'all_v02_tests_native_exit.json').read_text(encoding='utf-8-sig'))
    if native['native_exit_code'] != 0:
        raise RuntimeError('Native unit-test exit code has not passed')
    for name in ('coverage_tolerance.py','assess_saved.py','audit_visibility_full_timing.py',
                 'time_visibility_full500.py','freeze_visibility_final.py',
                 'build_visibility_confirmation.py','run_visibility_confirmation.py'):
        path = ROOT/'tools/pose_speedup_v02'/name
        sources[str(path)] = hashlib.sha256(path.read_bytes()).hexdigest()
    path = OUT/'final_candidate.json'
    if path.exists():
        previous = json.loads(path.read_text())
        if previous['sources'] != sources or previous['variant'] != NAME:
            raise RuntimeError('An incompatible candidate was already frozen')
        print(json.dumps(previous),flush=True)
        return
    frozen = dict(slot='C9',variant=NAME,quality_reference='R_work',parent='L_exact',
        callable='tools.pose_speedup_v02.run_visibility_prepared.predict',
        legacy_config=stable['legacy_config'],sources=sources,known_quality=quality,
        full500_timing=timing,frozen_utc=datetime.now(timezone.utc).isoformat(),
        layer_capacity_per_side=64,visibility_cache_capacity=256,cache_lifetime='one_frame',
        boundary_fallback=1e-12,coverage_threshold=.50,max_coverage_drop=.10,
        new_confirmation_required=True,default_replaced=False,ready_for_independent_confirmation=True)
    dump(path,frozen)
    print(json.dumps(frozen),flush=True)


if __name__ == '__main__':
    main()
