"""Persist independent tests without replacing previous test reports."""
import sys
import time
import unittest
from .common import ROOT, RUN, dump

def main():
    parent = RUN / 'tests'
    parent.mkdir(parents=True, exist_ok=True)
    number = 1
    while (parent / ('run%03d' % number)).exists(): number += 1
    out = parent / ('run%03d' % number)
    out.mkdir()
    suite = unittest.defaultTestLoader.discover(str(ROOT/'test'),
                                               pattern='test_pose_speedup_v01_*.py')
    started = time.perf_counter()
    with (out/'tests.log').open('w', encoding='utf-8') as handle:
        result = unittest.TextTestRunner(stream=handle, verbosity=2).run(suite)
    summary = dict(tests=result.testsRun, passed=result.wasSuccessful(),
        failures=[(str(t),s) for t,s in result.failures],
        errors=[(str(t),s) for t,s in result.errors], elapsed_s=time.perf_counter()-started)
    dump(out/'summary.json', summary)
    print(summary, flush=True)
    return 0 if result.wasSuccessful() else 1
if __name__ == '__main__': sys.exit(main())
