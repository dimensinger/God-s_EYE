"""Observable residual-gap routing; no frame labels or hidden truth inputs."""
import numpy as np
from .generation_pool import generate_pool
from .portfolio import unique,legacy_key,weak_proposals
from .portfolio_cache import spread
from tools.pose_joint_error.run_p3_baseline import sub_observation

def predict(record,baseline):
    if len(record.get('observed_rois',[]))!=1:
        raise ValueError('This isolated supplement experiment requires one ROI')
    sub=sub_observation(record,record['observed_rois'][0]);nv=len(sub['vertices_xy']);nc=len(sub['centers_xy'])
    old=baseline['prediction']['candidates'];blocked=nv<4 or nc==0
    support=max((c['observation_support'] for c in old),default=0)
    trigger=blocked or (nc>=2 and support<nv+nc)
    result=generate_pool(sub,full_limit=96) if trigger else dict(candidates=[],checked_pool=[],work_counts={})
    base=result['candidates'] if blocked and result['candidates'] else old
    if trigger and result['candidates'] and not blocked:
        pool=unique(base+sorted(result['checked_pool'],key=legacy_key))
        selected=spread(pool,np.asarray(sub['K']),protected=base)
    else:
        selected=base;pool=unique(base+sorted(result['checked_pool'],key=legacy_key))
    children,work=weak_proposals(selected,sub,24)
    enhanced=spread(pool+children,np.asarray(sub['K']),protected=selected)
    full=result['work_counts'].get('full_checks',0)
    assert full+work['full_checks']<=128
    return dict(M_supplement=dict(candidates=selected,full_checks=full),
                M_supplement_U=dict(candidates=enhanced,full_checks=full+work['full_checks'])),dict(
        blocked=blocked,trigger=trigger,observed_points=nv+nc,baseline_support=support,
        generation=result['work_counts'],checked_pool_size=len(result['checked_pool']),uncertainty=work)
