"""Conservative support upper bound, restricted to the original raw D4 pool."""
from contextlib import contextmanager
from types import FunctionType
import hashlib, heapq
import numpy as np
from tools.top64_uniform_error import solver

class DominatedRawCandidate(Exception):
    pass

def upper_support(q,v,c,K,geometry):
    projected=solver.project_state(q,K,geometry)
    if not all(np.isfinite(x).all() for x in projected): return None
    count=0
    for observed,predicted in zip((v,c),projected):
        observed=np.asarray(observed,float).reshape(-1,2)
        if not len(observed): continue
        distance=np.linalg.norm(observed[:,None]-predicted[None,:],axis=2)
        if not np.isfinite(distance).all(): return None
        count+=int(np.sum(distance.min(axis=1)<=5.+1e-9))
    return count

@contextmanager
def enabled(mode='observe'):
    if mode not in ('observe','active'): raise ValueError('Unknown bound mode')
    original=solver._generate_initial;original_item=solver._item
    reports=[]
    def generate(v,c,K,budget,route_mode='first',root_records=None,trace=None,
                 periodic_angles=True,schedule_mode='legacy'):
        args=(v,c,K,budget,route_mode,root_records,trace,periodic_angles,schedule_mode)
        if trace is not None or schedule_mode!='legacy' or budget.raw_root_limit<=0:
            return original(*args)
        heap=[];capacity=budget.raw_root_limit
        report=dict(mode=mode,proposals_seen=0,upper_checks=0,potential_skips=0,
                    exact_calls=0,actual_skips=0,bound_violations=0)
        def item(q,vertices,centers,camera,geometry,source,key,align=None):
            report['proposals_seen']+=1;upper=None;skip=False
            if len(heap)>=capacity:
                report['upper_checks']+=1
                upper=upper_support(q,vertices,centers,camera,geometry)
                skip=upper is not None and upper<heap[0]
                report['potential_skips']+=int(skip)
            if skip and mode=='active':
                report['actual_skips']+=1
                raise DominatedRawCandidate('Strict support upper bound below full-pool minimum')
            report['exact_calls']+=1
            value=original_item(q,vertices,centers,camera,geometry,source,key,align=align)
            support=value['match'].vertices.correct_count+value['match'].centers.correct_count
            if upper is not None and support>upper:
                report['bound_violations']+=1
                raise RuntimeError('Observed support exceeded upper bound')
            if len(heap)<capacity: heapq.heappush(heap,support)
            elif support>heap[0]: heapq.heapreplace(heap,support)
            return value
        namespace=dict(original.__globals__);namespace['_item']=item
        implementation=FunctionType(original.__code__,namespace,'bounded_raw_generation',original.__defaults__)
        implementation.__kwdefaults__=dict(original.__kwdefaults__ or {})
        result,diagnostics=implementation(*args)
        if report['bound_violations']:
            raise AssertionError('Upper-bound verification failed; original loop caught the inner error')
        report['raw_pool_signature']=[dict(source_key=str(x['source_key']),
            state=hashlib.sha256(np.asarray(x['q'],float).tobytes()).hexdigest(),cost=float(x['cost']),
            support=x['match'].vertices.correct_count+x['match'].centers.correct_count)
            for x in result]
        reports.append(report)
        return result,diagnostics
    solver._generate_initial=generate
    try:
        yield reports
    finally:
        solver._generate_initial=original
