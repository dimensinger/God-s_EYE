"""Independent exact AngularGrid acceleration. Fixed index, no query/member cache."""
import ctypes
import time
import types
from pathlib import Path
import numpy as np
D=Path(__file__).resolve().parent
LIB=ctypes.CDLL(str(D/'query.so'))
PTR=ctypes.c_void_p
LIB.query.argtypes=[PTR]*4+[ctypes.c_int64]*5+[PTR]*6
LIB.query.restype=ctypes.c_int

def prepare(grid):
    # Evaluate original NumPy geometry once on fixed bounds, not any test query.
    # Coordinate components are separable; only 28 KiB are retained.
    if hasattr(grid, "_compiled_bounds"):
        grid.query_one=types.MethodType(query_one,grid)
        return grid
    bounds=np.empty((7,64,2,4),dtype=np.float64)
    bb=np.repeat(np.arange(64)[:,None],3,axis=1)
    for depth in range(7):
        lo,hi=grid.bounds(bb,64>>depth)
        bounds[depth,:,0]=lo;bounds[depth,:,1]=hi
    grid._compiled_bounds=bounds
    assert grid.records.dtype.itemsize==24 and grid.offset.dtype in (np.dtype('int64'),np.dtype('uint64'))
    grid.query_one=types.MethodType(query_one,grid)
    return grid

def query_one(self,q,code,k=8,node_budget=200000,cell_budget=50000,entry_budget=200000):
    start=time.perf_counter();self._visited=[];q=np.asarray(q,dtype=np.float64)
    if q.shape!=(4,) or not np.isfinite(q).all() or not 0<=int(code)<8:raise ValueError('Invalid query')
    if k<1 or any(x<0 for x in (node_budget,cell_budget,entry_budget)):raise ValueError('Invalid k or budget')
    q=np.ascontiguousarray(q);ids=np.empty(k,np.int64);dd=np.empty(k,np.float64);keys=np.empty(k,np.uint64)
    # Each visited chunk has >=1 entry, and one partial chunk per leaf.
    cap=min(entry_budget,cell_budget+(entry_budget//65536))+1
    visited=np.empty((cap,2),np.int64);stats=np.empty(7,np.int64);front=np.empty(1,np.float64)
    arrays=[self.records,self.offset,self._compiled_bounds,q]
    ret=LIB.query(*[a.ctypes.data for a in arrays],int(code),int(k),int(node_budget),int(cell_budget),int(entry_budget),ids.ctypes.data,dd.ctypes.data,keys.ctypes.data,visited.ctypes.data,stats.ctypes.data,front.ctypes.data)
    if ret:raise RuntimeError('Compiled query failed')
    n,reason,nodes,cells,entries,nvis,hasfront=map(int,stats)
    self._visited=[tuple(map(int,row)) for row in visited[:nvis]]
    reasons=[None,'node_budget','cell_budget','entry_budget']
    return dict(ids=ids[:n].tolist(),distances=np.sqrt(dd[:n]).tolist(),distance2=dd[:n].tolist(),stable_keys=keys[:n].tolist(),status='truncated' if reason else 'exact',reason=reasons[reason],nodes=nodes,cells=cells,entries=entries,seconds=time.perf_counter()-start,frontier_lb2=float(front[0]) if hasfront else None)
