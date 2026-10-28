"""Two saved observations verify branch-local runtime against historical Top16."""
import json
from pathlib import Path
import numpy as np
from .adapter import Backend

def main():
    import core.pipeline.observation as host
    host_file=host.__file__
    fixtures=json.loads((Path(__file__).parent/'examples/pose_replays.json').read_text())
    differences=[]
    with Backend() as backend:
        for fixture in fixtures:
            result=backend.request('pose',observation=fixture['observation'])
            actual=result['prediction']['candidates'];expected=fixture['expected']
            assert len(actual)==len(expected)==16
            def values(cs):return np.asarray([c['rvec']+c['tvec']+[c['theta1_deg'],c['theta2_deg'],c['observation_cost']] for c in cs])
            delta=float(np.max(np.abs(values(actual)-values(expected))))
            # 跨平台BLAS/编译器末位差异，姿态参数与cost允许1e-4绝对容差。
            assert delta<1e-4,delta
            differences.append(delta)
    import core.pipeline.observation as after
    assert after.__file__==host_file
    print(json.dumps(dict(replays=len(fixtures),candidate_count=16,max_abs_differences=differences,host_core_unchanged=True)))

if __name__=='__main__':main()
