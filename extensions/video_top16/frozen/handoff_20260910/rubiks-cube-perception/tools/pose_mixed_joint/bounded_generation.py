"""Shared whole-frame budget for exclusive mixed-point or vertex-only routes."""
from . import mixed_initializers as mixed
from .vertex_only import generate_vertex_only
from .candidate_helpers import serialize

def generate(record,budget):
    if min(budget['systems'],budget['proposals'],budget['full_checks'])<=0:
        return dict(candidates=[],checked_pool=[],work_counts={})
    full=min(96,budget['full_checks'])
    if not len(record['centers_xy']):
        result=generate_vertex_only(record,dict(system_limit=budget['systems'],
            proposal_limit=budget['proposals'],full_checks_limit=full))
    else:
        captured=[];old=mixed._select_bounded_diverse_impl
        def capture(items,*a,**kw):
            captured.extend(serialize(x,i+1) for i,x in enumerate(items));return old(items,*a,**kw)
        mixed._select_bounded_diverse_impl=capture
        try:
            result=mixed.generate_mixed(record,dict(p3p_limit=budget['systems'],
                proposal_limit=budget['proposals'],full_checks_limit=full))
        finally: mixed._select_bounded_diverse_impl=old
        result['checked_pool']=captured
    w=result['work_counts']
    budget['systems']-=w.get('p3p_calls',0)+w.get('d4_calls',0)
    budget['proposals']-=w.get('pose_proposals',0)+w.get('projections',0)
    budget['full_checks']-=w.get('full_checks',0)
    assert all(v>=0 for v in budget.values())
    return result
