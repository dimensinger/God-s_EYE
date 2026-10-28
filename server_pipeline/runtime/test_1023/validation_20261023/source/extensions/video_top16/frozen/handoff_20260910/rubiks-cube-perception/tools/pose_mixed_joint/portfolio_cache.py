"""Exact memoization of repeated symmetric shape-distance evaluations."""
from . import portfolio

def spread(candidates,K,protected=()):
    old=portfolio.boundary_sample_distance;cache={}
    def cached(a,b):
        key=tuple(sorted((id(a),id(b))))
        if key not in cache: cache[key]=old(a,b)
        return cache[key]
    portfolio.boundary_sample_distance=cached
    try: return portfolio.spread(candidates,K,protected=protected)
    finally: portfolio.boundary_sample_distance=old

def solve_frame(record,legacy_config,variant='M',baseline_call=None):
    from . import online_solver
    old=online_solver.spread;online_solver.spread=spread
    try: return online_solver.solve_frame(record,legacy_config,variant,baseline_call)
    finally: online_solver.spread=old
