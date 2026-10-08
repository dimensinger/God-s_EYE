"""Run independent MJP numerical tests and persist their actual outcomes."""
import sys, unittest, time
from .common import ROOT,RUN,dump

def main():
    parent=RUN/'independent_geometry_tests';parent.mkdir(parents=True,exist_ok=True)
    index=1
    while (parent/('run%03d'%index)).exists(): index+=1
    out=parent/('run%03d'%index);out.mkdir()
    suite=unittest.defaultTestLoader.discover(str(ROOT/'test'),pattern='test_pose_mixed_joint_*.py')
    start=time.perf_counter()
    with (out/'tests.log').open('w',encoding='utf-8') as handle:
        result=unittest.TextTestRunner(stream=handle,verbosity=2).run(suite)
    summary=dict(tests=result.testsRun,failures=len(result.failures),errors=len(result.errors),
        passed=result.wasSuccessful(),elapsed_s=time.perf_counter()-start,
        output=str(out),accuracy_experiment=False,
        failures_details=[(str(t),s) for t,s in result.failures],
        errors_details=[(str(t),s) for t,s in result.errors])
    dump(out/'summary.json',summary)
    print(summary,flush=True)
    return 0 if result.wasSuccessful() else 1
if __name__=='__main__': sys.exit(main())
